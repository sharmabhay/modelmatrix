import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from modelmatrix.datasets import load_dataset
from modelmatrix.evaluate import evaluate_predictions
from modelmatrix.inference import (
    GenerationRequest,
    OllamaProvider
)
from modelmatrix.prompts import ARITHMETIC_SYSTEM_PROMPT

# 1. INFERENCE CONFIGURATION
BASE_URL = "http://127.0.0.1:11434"
MODEL = "gemma3:4b"
DATASET_PATH = Path("benchmarks/arithmetic_v1.json")
ARTIFACTS_DIR = Path("artifacts/inference_runs")

TEMPERATURE = 0.0
MAX_TOKENS = 64


# 2. LOAD THE EVALUATION DATASET
def main() -> None:
    dataset = load_dataset(DATASET_PATH)

    print("=" * 60)
    print("MODELMATRIX - LOCAL MODEL INFERENCE")
    print("=" * 60)

    print(f"Dataset: {dataset.name}")
    print(f"Version: {dataset.version}")
    print(f"Examples: {len(dataset.examples)}")
    print(f"SHA-256: {dataset.sha256}")
    print(f"Model: {MODEL}")


    # 3. INITIALIZE THE OLLAMA PROVIDER
    generations = []

    # The context manager guarantees that the HTTP client is closed after the inference requests finish.
    with OllamaProvider(base_url=BASE_URL, model=MODEL, timeout=300.0) as provider:

        # 4. GENERATE MODEL PREDICTIONS
        for index, example in enumerate(dataset.examples, start=1):
            request = GenerationRequest(
                system_prompt=ARITHMETIC_SYSTEM_PROMPT,
                user_prompt=example.input,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS
            )

            # Send one request to Ollama.
            generation = provider.generate(request)
            generations.append(generation)

            # Print the raw output without modifying it.
            print(
                f"[{index}/{len(dataset.examples)}] "
                f"[{example.id}] "
                f"Generated: {generation.text.strip()} "
                f"| Client latency: "
                f"{generation.client_latency_seconds:.3f}s"
            )


    # 5. EVALUATE GENERATED PREDICTIONS
    predictions = [generation.text for generation in generations]

    report = evaluate_predictions(dataset.examples, predictions)

    # Derive accuracy from the individual evaluation results.
    correct = sum(result.correct for result in report.results)
    total = len(dataset.examples)
    accuracy = (correct / total if total > 0 else 0.0)


    # 6. BUILD THE INFERENCE ARTIFACT
    run_id = uuid4().hex[:12]

    # Calculate aggregate client-side latency.
    total_client_latency = sum(generation.client_latency_seconds for generation in generations)
    average_client_latency = (total_client_latency / len(generations) if generations else 0.0)

    # Calculate aggregate server-side measurements.
    total_server_duration = sum(generation.total_duration_seconds or 0.0 for generation in generations)
    total_prompt_tokens = sum(generation.prompt_tokens or 0 for generation in generations)
    total_completion_tokens = sum(generation.completion_tokens or 0 for generation in generations)

    result_records = []

    # Associate each example with its generation and evaluation.
    for example, generation, evaluation in zip(dataset.examples, generations, report.results, strict=True):
        result_records.append(
            {
                "id": example.id,
                "input": example.input,
                "expected": example.expected,
                "generated_text": generation.text,
                "correct": evaluation.correct,
                "client_latency_seconds": (generation.client_latency_seconds),
                "total_duration_seconds": (generation.total_duration_seconds),
                "load_duration_seconds": (generation.load_duration_seconds),
                "prompt_tokens": generation.prompt_tokens,
                "prompt_eval_duration_seconds": (generation.prompt_eval_duration_seconds),
                "completion_tokens": generation.completion_tokens,
                "eval_duration_seconds": (generation.eval_duration_seconds),
                "tokens_per_second": generation.tokens_per_second
            }
        )

    artifact = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "sha256": dataset.sha256
        },
        "runtime": {
            "name": "ollama",
            "base_url": BASE_URL,
            "model": MODEL
        },
        "generation_config": {
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "system_prompt": ARITHMETIC_SYSTEM_PROMPT
        },
        "summary": {
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
            "total_client_latency_seconds": (total_client_latency),
            "average_client_latency_seconds": (average_client_latency),
            "total_server_duration_seconds": (total_server_duration),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": (total_completion_tokens)
        },
        "results": result_records
    }


    # 7. SAVE THE INFERENCE ARTIFACT
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = (ARTIFACTS_DIR / f"{run_id}.json")
    artifact_path.write_text(
        json.dumps(
            artifact,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


    # 8. PRINT THE EVALUATION SUMMARY
    print("\n" + "=" * 60)
    print("INFERENCE SUMMARY")
    print("=" * 60)

    print(f"Run ID: {run_id}")
    print(f"Model: {MODEL}")

    print(f"Accuracy: {accuracy * 100:.1f}%")
    print(f"Correct: {correct}/{total}")

    print(
        f"Total client latency: "
        f"{total_client_latency:.3f}s"
    )
    print(
        f"Average client latency: "
        f"{average_client_latency:.3f}s"
    )
    print(
        f"Total server duration: "
        f"{total_server_duration:.3f}s"
    )

    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")

    print(f"\nSaved artifact: {artifact_path}")


if __name__ == "__main__":
    main()
