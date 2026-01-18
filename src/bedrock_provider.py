"""AWS Bedrock provider for inference and fine-tuning."""

import json
import os
import time
from typing import Optional

import boto3
from botocore.exceptions import ClientError


class BedrockProvider:
    """AWS Bedrock provider for LLM inference and fine-tuning."""

    # Available models for fine-tuning on Bedrock
    FINETUNE_MODELS = {
        "amazon.titan-text-express-v1": "Amazon Titan Text Express",
        "amazon.titan-text-lite-v1": "Amazon Titan Text Lite",
        "meta.llama3-8b-instruct-v1:0": "Meta Llama 3 8B Instruct",
        "meta.llama3-70b-instruct-v1:0": "Meta Llama 3 70B Instruct",
        "cohere.command-text-v14": "Cohere Command",
        "cohere.command-light-text-v14": "Cohere Command Light",
    }

    # Models for inference only
    INFERENCE_MODELS = {
        "anthropic.claude-3-haiku-20240307-v1:0": "Claude 3 Haiku",
        "anthropic.claude-3-sonnet-20240229-v1:0": "Claude 3 Sonnet",
        "anthropic.claude-3-5-sonnet-20240620-v1:0": "Claude 3.5 Sonnet",
        "amazon.titan-text-express-v1": "Titan Text Express",
        "meta.llama3-8b-instruct-v1:0": "Llama 3 8B",
        "mistral.mistral-7b-instruct-v0:2": "Mistral 7B",
    }

    def __init__(
        self,
        region: Optional[str] = None,
        model_id: str = "anthropic.claude-3-haiku-20240307-v1:0",
        profile_name: Optional[str] = None,
    ):
        """Initialize Bedrock provider.

        Args:
            region: AWS region (defaults to AWS_DEFAULT_REGION or us-east-1)
            model_id: Model ID for inference
            profile_name: AWS profile name (optional)
        """
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.model_id = model_id

        session_kwargs = {"region_name": self.region}
        if profile_name:
            session_kwargs["profile_name"] = profile_name

        self.session = boto3.Session(**session_kwargs)
        self.bedrock_runtime = self.session.client("bedrock-runtime")
        self.bedrock = self.session.client("bedrock")
        self.s3 = self.session.client("s3")

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
        **kwargs,
    ) -> str:
        """Send chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text response
        """
        model_id = kwargs.get("model_id", self.model_id)

        # Handle different model formats
        if "anthropic" in model_id:
            return self._chat_anthropic(messages, max_tokens, temperature, model_id)
        elif "meta.llama" in model_id:
            return self._chat_llama(messages, max_tokens, temperature, model_id)
        elif "amazon.titan" in model_id:
            return self._chat_titan(messages, max_tokens, temperature, model_id)
        elif "mistral" in model_id:
            return self._chat_mistral(messages, max_tokens, temperature, model_id)
        else:
            raise ValueError(f"Unsupported model: {model_id}")

    def _chat_anthropic(
        self,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        model_id: str,
    ) -> str:
        """Chat with Anthropic Claude models."""
        # Extract system message
        system = None
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": chat_messages,
        }
        if system:
            body["system"] = system

        response = self.bedrock_runtime.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
        )

        result = json.loads(response["body"].read())
        return result["content"][0]["text"]

    def _chat_llama(
        self,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        model_id: str,
    ) -> str:
        """Chat with Meta Llama models."""
        # Convert to Llama prompt format
        prompt = self._format_llama_prompt(messages)

        body = {
            "prompt": prompt,
            "max_gen_len": max_tokens,
            "temperature": temperature,
        }

        response = self.bedrock_runtime.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
        )

        result = json.loads(response["body"].read())
        return result["generation"]

    def _chat_titan(
        self,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        model_id: str,
    ) -> str:
        """Chat with Amazon Titan models."""
        # Convert to Titan format
        prompt = self._format_titan_prompt(messages)

        body = {
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": max_tokens,
                "temperature": temperature,
            }
        }

        response = self.bedrock_runtime.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
        )

        result = json.loads(response["body"].read())
        return result["results"][0]["outputText"]

    def _chat_mistral(
        self,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        model_id: str,
    ) -> str:
        """Chat with Mistral models."""
        prompt = self._format_mistral_prompt(messages)

        body = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        response = self.bedrock_runtime.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
        )

        result = json.loads(response["body"].read())
        return result["outputs"][0]["text"]

    def _format_llama_prompt(self, messages: list[dict]) -> str:
        """Format messages for Llama models."""
        prompt = ""
        system = None

        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            elif msg["role"] == "user":
                if system:
                    prompt += f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                    system = None
                prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{msg['content']}<|eot_id|>"
            elif msg["role"] == "assistant":
                prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n{msg['content']}<|eot_id|>"

        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return prompt

    def _format_titan_prompt(self, messages: list[dict]) -> str:
        """Format messages for Titan models."""
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"{msg['content']}\n\n"
            elif msg["role"] == "user":
                prompt += f"User: {msg['content']}\n"
            elif msg["role"] == "assistant":
                prompt += f"Assistant: {msg['content']}\n"
        prompt += "Assistant: "
        return prompt

    def _format_mistral_prompt(self, messages: list[dict]) -> str:
        """Format messages for Mistral models."""
        prompt = "<s>"
        for msg in messages:
            if msg["role"] == "user":
                prompt += f"[INST] {msg['content']} [/INST]"
            elif msg["role"] == "assistant":
                prompt += f" {msg['content']}</s>"
        return prompt

    def hotel_assistant(self, query: str, **kwargs) -> str:
        """Convenience method for hotel assistant queries."""
        messages = [
            {"role": "system", "content": "You are a helpful hotel receptionist. Provide friendly, professional assistance to guests with their requests about rooms, amenities, services, and any other hotel-related inquiries."},
            {"role": "user", "content": query}
        ]
        return self.chat(messages, **kwargs)

    def upload_training_data(
        self,
        local_path: str,
        bucket: str,
        s3_key: str,
    ) -> str:
        """Upload training data to S3.

        Args:
            local_path: Local file path
            bucket: S3 bucket name
            s3_key: S3 object key

        Returns:
            S3 URI
        """
        self.s3.upload_file(local_path, bucket, s3_key)
        return f"s3://{bucket}/{s3_key}"

    def create_fine_tuning_job(
        self,
        job_name: str,
        base_model_id: str,
        training_data_uri: str,
        output_bucket: str,
        role_arn: str,
        hyperparameters: Optional[dict] = None,
        validation_data_uri: Optional[str] = None,
    ) -> dict:
        """Create a Bedrock fine-tuning job.

        Args:
            job_name: Unique job name
            base_model_id: Base model to fine-tune
            training_data_uri: S3 URI of training data
            output_bucket: S3 bucket for output
            role_arn: IAM role ARN with Bedrock permissions
            hyperparameters: Training hyperparameters
            validation_data_uri: Optional validation data S3 URI

        Returns:
            Job details
        """
        # Default hyperparameters
        hp = {
            "epochCount": "3",
            "batchSize": "4",
            "learningRate": "0.00001",
        }
        if hyperparameters:
            hp.update({k: str(v) for k, v in hyperparameters.items()})

        training_config = {
            "trainingDataConfig": {
                "s3Uri": training_data_uri,
            },
            "outputDataConfig": {
                "s3Uri": f"s3://{output_bucket}/bedrock-output/{job_name}/",
            },
        }

        if validation_data_uri:
            training_config["validationDataConfig"] = {
                "validators": [{"s3Uri": validation_data_uri}]
            }

        response = self.bedrock.create_model_customization_job(
            jobName=job_name,
            customModelName=f"{job_name}-model",
            roleArn=role_arn,
            baseModelIdentifier=base_model_id,
            customizationType="FINE_TUNING",
            hyperParameters=hp,
            **training_config,
        )

        return {
            "job_arn": response["jobArn"],
            "job_name": job_name,
            "base_model": base_model_id,
            "status": "SUBMITTED",
        }

    def get_fine_tuning_status(self, job_name: str) -> dict:
        """Get fine-tuning job status.

        Args:
            job_name: Job name

        Returns:
            Job status details
        """
        response = self.bedrock.get_model_customization_job(jobIdentifier=job_name)

        return {
            "job_name": response["jobName"],
            "status": response["status"],
            "base_model": response.get("baseModelIdentifier"),
            "custom_model_arn": response.get("outputModelArn"),
            "failure_message": response.get("failureMessage"),
        }

    def wait_for_fine_tuning(self, job_name: str, poll_interval: int = 60) -> dict:
        """Wait for fine-tuning job to complete.

        Args:
            job_name: Job name
            poll_interval: Seconds between status checks

        Returns:
            Final job status
        """
        print(f"Waiting for fine-tuning job '{job_name}' to complete...")

        while True:
            status = self.get_fine_tuning_status(job_name)
            print(f"  Status: {status['status']}")

            if status["status"] in ["Completed", "COMPLETED"]:
                print(f"\nFine-tuning complete!")
                print(f"  Custom model ARN: {status['custom_model_arn']}")
                return status
            elif status["status"] in ["Failed", "FAILED"]:
                print(f"\nFine-tuning failed: {status.get('failure_message')}")
                return status
            elif status["status"] in ["Stopped", "STOPPED"]:
                print(f"\nFine-tuning stopped")
                return status

            time.sleep(poll_interval)

    def list_custom_models(self) -> list:
        """List all custom fine-tuned models."""
        response = self.bedrock.list_custom_models()
        return [
            {
                "model_name": m["modelName"],
                "model_arn": m["modelArn"],
                "base_model": m.get("baseModelIdentifier"),
                "creation_time": m.get("creationTime"),
            }
            for m in response.get("modelSummaries", [])
        ]

    def create_provisioned_throughput(
        self,
        name: str,
        model_arn: str,
        model_units: int = 1,
    ) -> str:
        """Create provisioned throughput for a custom model.

        Note: Required to use fine-tuned models for inference.

        Args:
            name: Throughput name
            model_arn: Custom model ARN
            model_units: Number of model units

        Returns:
            Provisioned throughput ARN
        """
        response = self.bedrock.create_provisioned_model_throughput(
            provisionedModelName=name,
            modelId=model_arn,
            modelUnits=model_units,
        )
        return response["provisionedModelArn"]


def convert_to_bedrock_format(input_path: str, output_path: str, model_type: str = "titan") -> int:
    """Convert training data to Bedrock fine-tuning format.

    Args:
        input_path: Input JSONL file path
        output_path: Output JSONL file path
        model_type: Target model type ('titan', 'llama', 'cohere')

    Returns:
        Number of samples converted
    """
    with open(input_path, "r") as f:
        samples = [json.loads(line) for line in f]

    converted = []
    for sample in samples:
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        output_text = sample.get("output", "")

        if model_type == "titan":
            # Amazon Titan format
            if input_text:
                prompt = f"{instruction}\n\nUser: {input_text}\nAssistant:"
            else:
                prompt = f"{instruction}\n\nAssistant:"
            converted.append({
                "prompt": prompt,
                "completion": f" {output_text}"
            })

        elif model_type == "llama":
            # Llama format (chat)
            system = instruction
            converted.append({
                "prompt": f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{input_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                "completion": f"{output_text}<|eot_id|>"
            })

        elif model_type == "cohere":
            # Cohere format
            if input_text:
                prompt = f"{instruction}\n\n{input_text}"
            else:
                prompt = instruction
            converted.append({
                "prompt": prompt,
                "completion": output_text
            })

    with open(output_path, "w") as f:
        for item in converted:
            f.write(json.dumps(item) + "\n")

    print(f"Converted {len(converted)} samples to {output_path} ({model_type} format)")
    return len(converted)
