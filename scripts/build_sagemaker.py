#!/usr/bin/env python3
"""
Build and deploy LLM fine-tuning project on AWS SageMaker.

This script handles the complete workflow:
1. Package source code
2. Upload data and code to S3
3. Start training job
4. Deploy model to endpoint

Usage:
    python scripts/build_sagemaker.py --role <IAM_ROLE_ARN> --bucket <S3_BUCKET>
"""

import argparse
import json
import os
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def create_source_archive(output_path: str) -> str:
    """Create a tar.gz archive of the source code.

    Args:
        output_path: Path for the output archive

    Returns:
        Path to the created archive
    """
    project_root = get_project_root()

    include_files = [
        "train.py",
        "sagemaker_train.py",
        "requirements.txt",
        "src/__init__.py",
        "src/data_loader.py",
        "src/model.py",
        "src/trainer.py",
        "src/inference.py",
        "src/utils.py",
        "src/sagemaker_utils.py",
        "sagemaker/inference.py",
        "config/training_config.yaml",
    ]

    with tarfile.open(output_path, "w:gz") as tar:
        for file_path in include_files:
            full_path = project_root / file_path
            if full_path.exists():
                tar.add(full_path, arcname=file_path)
                print(f"  Added: {file_path}")
            else:
                print(f"  Warning: {file_path} not found, skipping")

    return output_path


def upload_to_s3(local_path: str, bucket: str, s3_key: str, s3_client) -> str:
    """Upload a file to S3.

    Args:
        local_path: Local file path
        bucket: S3 bucket name
        s3_key: S3 object key
        s3_client: Boto3 S3 client

    Returns:
        S3 URI of the uploaded file
    """
    s3_client.upload_file(local_path, bucket, s3_key)
    return f"s3://{bucket}/{s3_key}"


def check_bucket_exists(bucket: str, s3_client) -> bool:
    """Check if S3 bucket exists and is accessible."""
    try:
        s3_client.head_bucket(Bucket=bucket)
        return True
    except ClientError:
        return False


def create_bucket_if_needed(bucket: str, region: str, s3_client):
    """Create S3 bucket if it doesn't exist."""
    if not check_bucket_exists(bucket, s3_client):
        print(f"Creating S3 bucket: {bucket}")
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket)
        else:
            s3_client.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region}
            )


def get_huggingface_training_image(region: str) -> str:
    """Get the HuggingFace training container image URI."""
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
    return f"{account}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-training:2.1.0-transformers4.36.0-gpu-py310-cu121-ubuntu20.04"


def get_huggingface_inference_image(region: str) -> str:
    """Get the HuggingFace inference container image URI."""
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
    return f"{account}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.1.0-transformers4.36.0-gpu-py310-cu121-ubuntu20.04"


def start_training_job(
    job_name: str,
    role: str,
    bucket: str,
    source_uri: str,
    train_data_uri: str,
    hyperparameters: dict,
    instance_type: str,
    region: str,
    sagemaker_client,
) -> str:
    """Start a SageMaker training job.

    Returns:
        Training job ARN
    """
    image_uri = get_huggingface_training_image(region)

    training_job_config = {
        "TrainingJobName": job_name,
        "RoleArn": role,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        "HyperParameters": {
            **{k: str(v) for k, v in hyperparameters.items()},
            "sagemaker_submit_directory": f'"{source_uri}"',
            "sagemaker_program": '"sagemaker_train.py"',
        },
        "InputDataConfig": [
            {
                "ChannelName": "training",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": train_data_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{bucket}/output",
        },
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": 100,
        },
        "StoppingCondition": {
            "MaxRuntimeInSeconds": 86400,
        },
        "EnableManagedSpotTraining": False,
    }

    response = sagemaker_client.create_training_job(**training_job_config)
    return response["TrainingJobArn"]


def wait_for_training(job_name: str, sagemaker_client):
    """Wait for training job to complete."""
    print(f"\nWaiting for training job '{job_name}' to complete...")
    print("This may take a while. You can also monitor progress in the AWS Console.")

    waiter = sagemaker_client.get_waiter("training_job_completed_or_stopped")
    waiter.wait(
        TrainingJobName=job_name,
        WaiterConfig={"Delay": 30, "MaxAttempts": 480}  # 4 hours max
    )

    response = sagemaker_client.describe_training_job(TrainingJobName=job_name)
    return response


def deploy_model(
    model_name: str,
    endpoint_name: str,
    model_data_uri: str,
    role: str,
    instance_type: str,
    region: str,
    sagemaker_client,
):
    """Deploy a trained model to a SageMaker endpoint."""
    image_uri = get_huggingface_inference_image(region)

    # Create model
    print(f"Creating model: {model_name}")
    sagemaker_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data_uri,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": model_data_uri,
            },
        },
        ExecutionRoleArn=role,
    )

    # Create endpoint config
    config_name = f"{model_name}-config"
    print(f"Creating endpoint config: {config_name}")
    sagemaker_client.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "primary",
                "ModelName": model_name,
                "InstanceType": instance_type,
                "InitialInstanceCount": 1,
            }
        ],
    )

    # Create endpoint
    print(f"Creating endpoint: {endpoint_name}")
    sagemaker_client.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=config_name,
    )

    return endpoint_name


def wait_for_endpoint(endpoint_name: str, sagemaker_client):
    """Wait for endpoint to be in service."""
    print(f"\nWaiting for endpoint '{endpoint_name}' to be ready...")
    print("This may take 5-10 minutes...")

    waiter = sagemaker_client.get_waiter("endpoint_in_service")
    waiter.wait(
        EndpointName=endpoint_name,
        WaiterConfig={"Delay": 30, "MaxAttempts": 60}
    )

    return sagemaker_client.describe_endpoint(EndpointName=endpoint_name)


def test_endpoint(endpoint_name: str, region: str):
    """Test the deployed endpoint with a sample request."""
    runtime_client = boto3.client("sagemaker-runtime", region_name=region)

    test_payload = {
        "instruction": "You are a hotel receptionist. Help the guest with their request.",
        "input": "Do you have any rooms available for tonight?",
        "max_new_tokens": 256,
        "temperature": 0.7,
    }

    print(f"\nTesting endpoint with sample request...")
    print(f"Input: {test_payload['input']}")

    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps(test_payload),
    )

    result = json.loads(response["Body"].read().decode())
    print(f"\nResponse: {result.get('generated_text', result)}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Build and deploy LLM fine-tuning on AWS SageMaker"
    )
    parser.add_argument(
        "--role",
        required=True,
        help="IAM role ARN for SageMaker (e.g., arn:aws:iam::123456789:role/SageMakerRole)",
    )
    parser.add_argument(
        "--bucket",
        required=True,
        help="S3 bucket name for data and artifacts",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region (defaults to configured region)",
    )
    parser.add_argument(
        "--train-data",
        default="data/example_dataset.jsonl",
        help="Path to training data file",
    )
    parser.add_argument(
        "--model-name",
        default="meta-llama/Llama-3.2-1B",
        help="Base model name from HuggingFace",
    )
    parser.add_argument(
        "--instance-type",
        default="ml.g5.2xlarge",
        help="Training instance type",
    )
    parser.add_argument(
        "--inference-instance-type",
        default="ml.g5.xlarge",
        help="Inference instance type",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per device",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--quantization",
        default="4bit",
        choices=["4bit", "8bit", "none"],
        help="Quantization type",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training and only deploy (requires --model-artifact)",
    )
    parser.add_argument(
        "--model-artifact",
        help="S3 URI of existing model artifact (for --skip-training)",
    )
    parser.add_argument(
        "--skip-deploy",
        action="store_true",
        help="Skip deployment after training",
    )
    parser.add_argument(
        "--job-name",
        help="Custom training job name",
    )

    args = parser.parse_args()

    # Setup AWS clients
    session = boto3.Session()
    region = args.region or session.region_name or "us-west-2"

    s3_client = session.client("s3", region_name=region)
    sagemaker_client = session.client("sagemaker", region_name=region)

    print("=" * 60)
    print("LLM Fine-Tuning on AWS SageMaker")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Region: {region}")
    print(f"  Bucket: {args.bucket}")
    print(f"  Model: {args.model_name}")
    print(f"  Instance: {args.instance_type}")
    print(f"  Quantization: {args.quantization}")

    # Generate unique names
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_name = args.job_name or f"hotel-llm-{timestamp}"
    model_name = f"hotel-llm-model-{timestamp}"
    endpoint_name = f"hotel-llm-endpoint-{timestamp}"

    # Ensure bucket exists
    create_bucket_if_needed(args.bucket, region, s3_client)

    model_artifact_uri = args.model_artifact

    if not args.skip_training:
        # Package source code
        print("\n[1/4] Packaging source code...")
        with tempfile.TemporaryDirectory() as tmpdir:
            source_archive = os.path.join(tmpdir, "sourcedir.tar.gz")
            create_source_archive(source_archive)

            # Upload source code
            print("\n[2/4] Uploading to S3...")
            source_uri = upload_to_s3(
                source_archive,
                args.bucket,
                f"source/{job_name}/sourcedir.tar.gz",
                s3_client,
            )
            print(f"  Source code: {source_uri}")

        # Upload training data
        project_root = get_project_root()
        train_data_path = project_root / args.train_data

        if not train_data_path.exists():
            print(f"Error: Training data not found: {train_data_path}")
            sys.exit(1)

        train_data_uri = upload_to_s3(
            str(train_data_path),
            args.bucket,
            f"data/{job_name}/train.jsonl",
            s3_client,
        )
        print(f"  Training data: {train_data_uri}")

        # Start training
        print("\n[3/4] Starting training job...")
        hyperparameters = {
            "model_name": args.model_name,
            "quantization": args.quantization,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "lora_r": 16,
            "lora_alpha": 32,
            "max_seq_length": 2048,
        }

        job_arn = start_training_job(
            job_name=job_name,
            role=args.role,
            bucket=args.bucket,
            source_uri=source_uri,
            train_data_uri=os.path.dirname(train_data_uri) + "/",
            hyperparameters=hyperparameters,
            instance_type=args.instance_type,
            region=region,
            sagemaker_client=sagemaker_client,
        )

        print(f"  Job name: {job_name}")
        print(f"  Job ARN: {job_arn}")
        print(f"\n  Monitor in AWS Console:")
        print(f"  https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/jobs/{job_name}")

        # Wait for training
        result = wait_for_training(job_name, sagemaker_client)

        if result["TrainingJobStatus"] != "Completed":
            print(f"\nTraining failed with status: {result['TrainingJobStatus']}")
            if "FailureReason" in result:
                print(f"Reason: {result['FailureReason']}")
            sys.exit(1)

        print(f"\nTraining completed successfully!")
        model_artifact_uri = result["ModelArtifacts"]["S3ModelArtifacts"]
        print(f"  Model artifacts: {model_artifact_uri}")

    # Deploy
    if not args.skip_deploy:
        if not model_artifact_uri:
            print("Error: No model artifact URI. Use --model-artifact or run training first.")
            sys.exit(1)

        print("\n[4/4] Deploying model to endpoint...")
        deploy_model(
            model_name=model_name,
            endpoint_name=endpoint_name,
            model_data_uri=model_artifact_uri,
            role=args.role,
            instance_type=args.inference_instance_type,
            region=region,
            sagemaker_client=sagemaker_client,
        )

        # Wait for endpoint
        endpoint_result = wait_for_endpoint(endpoint_name, sagemaker_client)

        if endpoint_result["EndpointStatus"] != "InService":
            print(f"\nEndpoint deployment failed: {endpoint_result['EndpointStatus']}")
            sys.exit(1)

        print(f"\nEndpoint is ready!")
        print(f"  Endpoint name: {endpoint_name}")

        # Test endpoint
        try:
            test_endpoint(endpoint_name, region)
        except Exception as e:
            print(f"  Warning: Test failed: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("Deployment Complete!")
    print("=" * 60)

    if not args.skip_training:
        print(f"\nTraining Job: {job_name}")
        print(f"Model Artifacts: {model_artifact_uri}")

    if not args.skip_deploy:
        print(f"\nEndpoint: {endpoint_name}")
        print(f"\nTo invoke the endpoint:")
        print(f"""
import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='{region}')

response = runtime.invoke_endpoint(
    EndpointName='{endpoint_name}',
    ContentType='application/json',
    Body=json.dumps({{
        "instruction": "You are a hotel receptionist. Help the guest with their request.",
        "input": "I'd like to book a room for tonight",
        "max_new_tokens": 256,
        "temperature": 0.7
    }})
)

result = json.loads(response['Body'].read().decode())
print(result['generated_text'])
""")

        print(f"\nTo delete the endpoint (stop billing):")
        print(f"  aws sagemaker delete-endpoint --endpoint-name {endpoint_name}")
        print(f"  aws sagemaker delete-endpoint-config --endpoint-config-name {model_name}-config")
        print(f"  aws sagemaker delete-model --model-name {model_name}")


if __name__ == "__main__":
    main()
