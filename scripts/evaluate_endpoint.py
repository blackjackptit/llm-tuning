#!/usr/bin/env python3
"""Evaluation script for SageMaker endpoint."""

import argparse
import json
import time
from pathlib import Path

import boto3


def load_test_data(test_path: str) -> list[dict]:
    """Load test data from JSONL file."""
    with open(test_path, "r") as f:
        return [json.loads(line) for line in f]


def invoke_endpoint(
    runtime_client,
    endpoint_name: str,
    instruction: str,
    input_text: str,
    max_new_tokens: int = 200,
    temperature: float = 0.1,
) -> str:
    """Invoke the SageMaker endpoint."""
    if input_text:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": temperature > 0,
        }
    }

    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps(payload),
    )

    result = json.loads(response["Body"].read().decode())
    generated = result[0]["generated_text"].split("### Response:\n")[-1]
    # Clean up - stop at next instruction if present
    if "###" in generated:
        generated = generated.split("###")[0]
    return generated.strip()


def calculate_similarity(expected: str, predicted: str) -> float:
    """Calculate simple word overlap similarity."""
    expected_words = set(expected.lower().split())
    predicted_words = set(predicted.lower().split())

    if not expected_words:
        return 0.0

    overlap = expected_words.intersection(predicted_words)
    precision = len(overlap) / len(predicted_words) if predicted_words else 0
    recall = len(overlap) / len(expected_words)

    if precision + recall == 0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return f1


def main():
    parser = argparse.ArgumentParser(description="Evaluate SageMaker endpoint")
    parser.add_argument(
        "--endpoint",
        type=str,
        required=True,
        help="SageMaker endpoint name",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="Path to test data (JSONL)",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="eu-central-1",
        help="AWS region",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum samples to evaluate",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save evaluation results",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Endpoint Evaluation")
    print("=" * 60)

    runtime = boto3.client("sagemaker-runtime", region_name=args.region)

    print(f"\nEndpoint: {args.endpoint}")
    print(f"Test data: {args.test_data}")

    test_samples = load_test_data(args.test_data)
    if args.max_samples:
        test_samples = test_samples[:args.max_samples]

    print(f"Evaluating {len(test_samples)} samples...")
    print()

    results = []
    total_similarity = 0
    total_latency = 0

    for i, sample in enumerate(test_samples):
        instruction = sample.get("instruction", "")
        input_text = sample.get("input", "")
        expected = sample.get("output", "")

        start = time.time()
        try:
            prediction = invoke_endpoint(
                runtime,
                args.endpoint,
                instruction,
                input_text,
            )
            latency = time.time() - start
            similarity = calculate_similarity(expected, prediction)

            results.append({
                "instruction": instruction,
                "input": input_text,
                "expected": expected,
                "prediction": prediction,
                "similarity": similarity,
                "latency": latency,
            })

            total_similarity += similarity
            total_latency += latency

            print(f"[{i+1}/{len(test_samples)}] Similarity: {similarity:.2%} | Latency: {latency:.2f}s")
            print(f"  Input: {input_text[:50]}...")
            print(f"  Expected: {expected[:50]}...")
            print(f"  Predicted: {prediction[:50]}...")
            print()

        except Exception as e:
            print(f"[{i+1}/{len(test_samples)}] Error: {e}")
            results.append({
                "instruction": instruction,
                "input": input_text,
                "expected": expected,
                "error": str(e),
            })

    # Summary
    successful = [r for r in results if "prediction" in r]
    avg_similarity = total_similarity / len(successful) if successful else 0
    avg_latency = total_latency / len(successful) if successful else 0

    print("=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"  Total samples: {len(test_samples)}")
    print(f"  Successful: {len(successful)}")
    print(f"  Average similarity (F1): {avg_similarity:.2%}")
    print(f"  Average latency: {avg_latency:.2f}s")

    # Save results
    if args.output:
        output_data = {
            "endpoint": args.endpoint,
            "test_data": args.test_data,
            "num_samples": len(test_samples),
            "num_successful": len(successful),
            "avg_similarity": avg_similarity,
            "avg_latency": avg_latency,
            "results": results,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
