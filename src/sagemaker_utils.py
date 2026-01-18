"""AWS SageMaker utilities for training and deployment."""

import json
import os
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import boto3


class SageMakerManager:
    """Manages SageMaker training jobs and endpoints."""

    def __init__(
        self,
        role: str,
        region: Optional[str] = None,
        session: Optional[boto3.Session] = None,
    ):
        """Initialize SageMaker manager.

        Args:
            role: IAM role ARN for SageMaker
            region: AWS region (defaults to session region)
            session: Optional boto3 session
        """
        self.session = session or boto3.Session()
        self.region = region or self.session.region_name
        self.role = role

        self.sagemaker_client = self.session.client("sagemaker", region_name=self.region)
        self.s3_client = self.session.client("s3", region_name=self.region)

    def upload_to_s3(
        self,
        local_path: str,
        bucket: str,
        s3_prefix: str,
    ) -> str:
        """Upload file or directory to S3.

        Args:
            local_path: Local file or directory path
            bucket: S3 bucket name
            s3_prefix: S3 key prefix

        Returns:
            S3 URI of the uploaded content
        """
        local_path = Path(local_path)

        if local_path.is_file():
            s3_key = f"{s3_prefix}/{local_path.name}"
            self.s3_client.upload_file(str(local_path), bucket, s3_key)
            return f"s3://{bucket}/{s3_key}"

        elif local_path.is_dir():
            for file_path in local_path.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(local_path)
                    s3_key = f"{s3_prefix}/{relative_path}"
                    self.s3_client.upload_file(str(file_path), bucket, s3_key)
            return f"s3://{bucket}/{s3_prefix}"

        raise ValueError(f"Path does not exist: {local_path}")

    def create_training_job(
        self,
        job_name: str,
        image_uri: str,
        train_data_uri: str,
        output_uri: str,
        hyperparameters: dict,
        instance_type: str = "ml.g5.2xlarge",
        instance_count: int = 1,
        volume_size_gb: int = 100,
        max_runtime_seconds: int = 86400,
        eval_data_uri: Optional[str] = None,
        source_dir: Optional[str] = None,
        entry_point: str = "sagemaker_train.py",
    ) -> str:
        """Create and start a SageMaker training job.

        Args:
            job_name: Name for the training job
            image_uri: Docker image URI for training
            train_data_uri: S3 URI for training data
            output_uri: S3 URI for model output
            hyperparameters: Training hyperparameters
            instance_type: EC2 instance type
            instance_count: Number of training instances
            volume_size_gb: Size of storage volume
            max_runtime_seconds: Maximum training time
            eval_data_uri: Optional S3 URI for evaluation data
            source_dir: Local directory with training code
            entry_point: Training script filename

        Returns:
            Training job ARN
        """
        input_data_config = [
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
        ]

        if eval_data_uri:
            input_data_config.append({
                "ChannelName": "eval",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": eval_data_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            })

        # Convert hyperparameters to strings
        hp_strings = {k: str(v) for k, v in hyperparameters.items()}

        training_job_config = {
            "TrainingJobName": job_name,
            "RoleArn": self.role,
            "AlgorithmSpecification": {
                "TrainingImage": image_uri,
                "TrainingInputMode": "File",
            },
            "HyperParameters": hp_strings,
            "InputDataConfig": input_data_config,
            "OutputDataConfig": {
                "S3OutputPath": output_uri,
            },
            "ResourceConfig": {
                "InstanceType": instance_type,
                "InstanceCount": instance_count,
                "VolumeSizeInGB": volume_size_gb,
            },
            "StoppingCondition": {
                "MaxRuntimeInSeconds": max_runtime_seconds,
            },
        }

        response = self.sagemaker_client.create_training_job(**training_job_config)
        return response["TrainingJobArn"]

    def wait_for_training_job(self, job_name: str) -> dict:
        """Wait for a training job to complete.

        Args:
            job_name: Name of the training job

        Returns:
            Training job description
        """
        waiter = self.sagemaker_client.get_waiter("training_job_completed_or_stopped")
        waiter.wait(TrainingJobName=job_name)

        return self.sagemaker_client.describe_training_job(TrainingJobName=job_name)

    def create_model(
        self,
        model_name: str,
        model_data_uri: str,
        image_uri: str,
        environment: Optional[dict] = None,
    ) -> str:
        """Create a SageMaker model from training artifacts.

        Args:
            model_name: Name for the model
            model_data_uri: S3 URI of model artifacts
            image_uri: Docker image URI for inference
            environment: Environment variables for the container

        Returns:
            Model ARN
        """
        container_config = {
            "Image": image_uri,
            "ModelDataUrl": model_data_uri,
            "Mode": "SingleModel",
        }

        if environment:
            container_config["Environment"] = environment

        response = self.sagemaker_client.create_model(
            ModelName=model_name,
            PrimaryContainer=container_config,
            ExecutionRoleArn=self.role,
        )

        return response["ModelArn"]

    def create_endpoint_config(
        self,
        config_name: str,
        model_name: str,
        instance_type: str = "ml.g5.xlarge",
        instance_count: int = 1,
    ) -> str:
        """Create an endpoint configuration.

        Args:
            config_name: Name for the endpoint config
            model_name: Name of the model to deploy
            instance_type: EC2 instance type
            instance_count: Number of instances

        Returns:
            Endpoint config ARN
        """
        response = self.sagemaker_client.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[
                {
                    "VariantName": "primary",
                    "ModelName": model_name,
                    "InstanceType": instance_type,
                    "InitialInstanceCount": instance_count,
                }
            ],
        )

        return response["EndpointConfigArn"]

    def create_endpoint(
        self,
        endpoint_name: str,
        config_name: str,
    ) -> str:
        """Create and deploy a SageMaker endpoint.

        Args:
            endpoint_name: Name for the endpoint
            config_name: Name of the endpoint configuration

        Returns:
            Endpoint ARN
        """
        response = self.sagemaker_client.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name,
        )

        return response["EndpointArn"]

    def wait_for_endpoint(self, endpoint_name: str) -> dict:
        """Wait for an endpoint to be in service.

        Args:
            endpoint_name: Name of the endpoint

        Returns:
            Endpoint description
        """
        waiter = self.sagemaker_client.get_waiter("endpoint_in_service")
        waiter.wait(EndpointName=endpoint_name)

        return self.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)

    def invoke_endpoint(
        self,
        endpoint_name: str,
        payload: dict,
    ) -> dict:
        """Invoke a deployed endpoint.

        Args:
            endpoint_name: Name of the endpoint
            payload: Request payload

        Returns:
            Response from the endpoint
        """
        runtime_client = self.session.client(
            "sagemaker-runtime",
            region_name=self.region,
        )

        response = runtime_client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Body=json.dumps(payload),
        )

        return json.loads(response["Body"].read().decode())

    def delete_endpoint(self, endpoint_name: str) -> None:
        """Delete an endpoint and its configuration.

        Args:
            endpoint_name: Name of the endpoint to delete
        """
        endpoint_desc = self.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        config_name = endpoint_desc["EndpointConfigName"]

        self.sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
        self.sagemaker_client.delete_endpoint_config(EndpointConfigName=config_name)


def package_source_code(
    source_dir: str,
    output_path: str,
    include_patterns: Optional[list] = None,
) -> str:
    """Package source code into a tarball for SageMaker.

    Args:
        source_dir: Directory containing source code
        output_path: Path for the output tarball
        include_patterns: List of glob patterns to include

    Returns:
        Path to the created tarball
    """
    source_dir = Path(source_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    include_patterns = include_patterns or ["*.py", "src/**/*.py", "requirements.txt", "config/**/*.yaml"]

    with tarfile.open(output_path, "w:gz") as tar:
        for pattern in include_patterns:
            for file_path in source_dir.glob(pattern):
                if file_path.is_file():
                    arcname = file_path.relative_to(source_dir)
                    tar.add(file_path, arcname=arcname)

    return str(output_path)


def get_huggingface_image_uri(
    region: str,
    framework_version: str = "2.1.0",
    py_version: str = "py310",
    instance_type: str = "ml.g5.2xlarge",
) -> str:
    """Get the HuggingFace Deep Learning Container image URI.

    Args:
        region: AWS region
        framework_version: PyTorch version
        py_version: Python version
        instance_type: Instance type (determines GPU vs CPU image)

    Returns:
        Docker image URI
    """
    # Determine if GPU image is needed
    gpu_instances = ["ml.p", "ml.g"]
    is_gpu = any(instance_type.startswith(prefix) for prefix in gpu_instances)

    device = "gpu" if is_gpu else "cpu"

    # HuggingFace DLC registry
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

    return f"{account}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-training:{framework_version}-transformers4.36.0-{device}-{py_version}-cu121-ubuntu20.04"


def generate_job_name(prefix: str = "llm-finetune") -> str:
    """Generate a unique job name with timestamp.

    Args:
        prefix: Job name prefix

    Returns:
        Unique job name
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{timestamp}"
