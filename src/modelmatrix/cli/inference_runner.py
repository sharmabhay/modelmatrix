import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from modelmatrix.evaluation.datasets import load_dataset
from modelmatrix.evaluation.evaluator import evaluate_predictions
from modelmatrix.inference.provider import (
    GenerationRequest,
    OllamaProvider
)
from modelmatrix.prompts import ARITHMETIC_SYSTEM_PROMPT
from modelmatrix.cli.arguments import parse_inference_arguments

# 1. INFERENCE CONFIGURATION
BASE_URL = "http://127.0.0.1:11434"
DATASET_PATH = Path("benchmarks/arithmetic_v1.json")
ARTIFACTS_DIR = Path("artifacts/inference_runs")

TEMPERATURE = 0.0
MAX_TOKENS = 64


# 2. OPTIONAL METRIC AGGREGATION
def sum_optional_metrics(values: list[int | float | None]) -> int | float | None:
    """
    Calculate a complete aggregate only when every required measurement is available.
    Missing measurements must not be treated as zero.
    """

    if not values:
        return None
    if any(value is None for value in values):
        return None

    return sum(value for value in values if value is not None)


# 3. MAIN INFERENCE EXECUTION
def main(argv: list[str] | None = None) -> None:
    args = parse_inference_arguments(argv)
    dataset = load_dataset(DATASET_PATH)

    run_id = uuid4().hex[:12]
    started_at = datetime.now(timezone.utc).isoformat()

    print("=" * 65)
    print("MODELMATRIX - INFERENCE EVALUATION")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Dataset: {dataset.name}")
    print(f"Version: {dataset.version}")
    print(f"Examples: {len(dataset.examples)}")
    print(f"SHA-256: {dataset.sha256}")
    print(f"Model: {args.model}")
    print(f"Context length: {args.context_length}")
    print(f"Thinking: {args.think}")


    # 4. INITIALIZE THE OLLAMA PROVIDER
    generations = []

    # Context manager guarantees that HTTP client is closed after inference requests finish.
    with OllamaProvider(base_url=BASE_URL, model=args.model, timeout=300.0) as provider:

        # 5. EXECUTE DATASET EXAMPLES
        for example in dataset.examples:
            request = GenerationRequest(
                system_prompt=ARITHMETIC_SYSTEM_PROMPT,
                user_prompt=example.input,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                context_length=args.context_length,
                think=args.think
            )

            # Send a request to Ollama.
            generation = provider.generate(request)
            generations.append(generation)

            print(
                f"{example.id} | "
                f"Response: {generation.text.strip()} | "
                f"Latency: {generation.client_latency_seconds:.3f}s"
            )


    # 6. EVALUATE MODEL PREDICTIONS
    predictions = [generation.text for generation in generations]
    report = evaluate_predictions(dataset.examples, predictions)

    # Derive accuracy from individual evaluation results.
    total = len(report.results)
    correct = sum(result.correct for result in report.results)
    accuracy = correct / total


    # 7. AGGREGATE INFERENCE METRICS
    total_client_latency = sum(generation.client_latency_seconds for generation in generations)
    average_client_latency = total_client_latency / total

    total_server_duration = sum_optional_metrics([generation.total_duration_seconds for generation in generations])
    total_prompt_tokens = sum_optional_metrics([generation.prompt_tokens for generation in generations])
    total_completion_tokens = sum_optional_metrics([generation.completion_tokens for generation in generations])


    # 8. CONSTRUCT INDIVIDUAL RESULT RECORDS AND INFERENCE ARTIFACT
    result_records = []
    for example, generation, evaluation in zip(dataset.examples, generations, report.results, strict=True):
        result_records.append(
            {
                "id": example.id,
                "input": example.input,
                "expected": example.expected,
                "generated_text": generation.text,
                "correct": evaluation.correct,
                "client_latency_seconds": generation.client_latency_seconds,
                "total_duration_seconds": generation.total_duration_seconds,
                "load_duration_seconds": generation.load_duration_seconds,
                "prompt_tokens": generation.prompt_tokens,
                "prompt_duration_seconds": generation.prompt_duration_seconds,
                "prompt_tokens_per_second": generation.prompt_tokens_per_second,
                "completion_tokens": generation.completion_tokens,
                "completion_duration_seconds": generation.completion_duration_seconds,
                "completion_tokens_per_second": generation.completion_tokens_per_second,
                "done_reason": generation.done_reason
            }
        )

    artifact = {
        "schema_version": "3.0.0",
        "artifact_type": "inference_run",
        "run_id": run_id,
        "started_at": started_at,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "sha256": dataset.sha256
        },
        "runtime": {
            "name": "ollama",
            "base_url": BASE_URL,
            "model": args.model
        },
        "generation_config": {
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "system_prompt": ARITHMETIC_SYSTEM_PROMPT,
            "context_length": args.context_length,
            "think": args.think,
            "streaming": False
        },
        "summary": {
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "total_client_latency_seconds": total_client_latency,
            "average_client_latency_seconds": average_client_latency,
            "total_server_duration_seconds": total_server_duration,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "length_limit_count": sum(generation.done_reason == "length" for generation in generations),
            "unknown_done_reason_count": sum(generation.done_reason is None for generation in generations),
            "empty_response_count": sum(not generation.text.strip() for generation in generations)
        },
        "results": result_records
    }


    # 9. SAVE THE INFERENCE ARTIFACT
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = (ARTIFACTS_DIR / f"{run_id}.json")
    with artifact_path.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, indent=4, ensure_ascii=False, allow_nan=False)


    # 10. PRINT EVALUATION SUMMARY
    print("\n" + "=" * 65)
    print("INFERENCE EVALUATION COMPLETE")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Model: {args.model}")
    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}/{total}")
    print(f"Accuracy: {accuracy * 100:.1f}%")
    print(f"Total client latency: {total_client_latency:.3f}s")
    print(f"Average client latency: {average_client_latency:.3f}s")
    print(f"Total server duration: {total_server_duration:.3f}s")
    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")

    print(f"\nSaved artifact: {artifact_path}")


if __name__ == "__main__":
    main()
