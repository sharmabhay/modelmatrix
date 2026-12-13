import argparse
import json
import platform
import httpx
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from modelmatrix.inference import (
    GenerationRequest,
    OllamaProvider
)
from modelmatrix.benchmarks import (
    MIN_PERCENTILE_SAMPLES,
    create_measurement_record,
    summarize_workload
)

# 1. BENCHMARK CONFIGURATION
BASE_URL = "http://127.0.0.1:11434"
MODEL = "gemma3:4b"
ARTIFACTS_DIR = Path("artifacts/benchmark_runs")

TEMPERATURE = 0.0
DEFAULT_WARMUP_RUNS = 2
DEFAULT_MEASURED_RUNS = 5

SYSTEM_PROMPT = """
You are an AI systems engineering assistant.

Answer the user's question accurately and directly.
Follow the requested response length.
Avoid unnecessary introductory commentary.
""".strip()


# 2. DEFINE BENCHMARK WORKLOADS
BENCHMARK_CASES = [
    {
        "name": "short",
        "prompt": "Explain what a KV-cache is in one concise sentence.",
        "max_tokens": 48
    },
    {
        "name": "medium",
        "prompt": (
            "Explain how a KV-cache reduces repeated computation during autoregressive generation. "
            "Write approximately 100 words."
        ),
        "max_tokens": 160
    },
    {
        "name": "long",
        "prompt": (
            "Explain KV-cache memory scaling in transformer inference. "
            "Cover the number of layers, KV heads, head dimension, sequence length, and data type. "
            "Write approximately 200 words."
        ),
        "max_tokens": 320
    }
]


# 3. COMMAND-LINE ARGUMENTS
def parse_arguments() -> argparse.Namespace:
    """Allow the user to configure benchmark repetitions without modifying the source code."""

    parser = argparse.ArgumentParser(description="Run modelmatrix inference benchmarks")
    parser.add_argument(
        "--warmups",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help="Number of warm-up requests per workload"
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_MEASURED_RUNS,
        help="Number of measured requests per workload"
    )
    args = parser.parse_args()

    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    return args


# 4. RUNTIME METADATA COLLECTION
def get_runtime_metadata(endpoint: str) -> dict:
    """
    Retrieve Ollama runtime metadata outside the timed inference requests.
    Metadata collection is best-effort because different installed runtime versions may expose different fields.
    """

    try:
        response = httpx.get(f"{BASE_URL}/{endpoint}", timeout=5.0)
        response.raise_for_status()

        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")

        return data
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "error": str(exc)
        }


# 5. FORMAT OPTIONAL NUMERIC METRICS
def format_metric(
    value: float | int | None,
    unit: str = ""
) -> str:
    """Format a metric for console output without attempting to format missing values."""

    if value is None:
        return "unavailable"

    return f"{value:.3f}{unit}"


# 6. EXECUTE AN INDIVIDUAL WORKLOAD
def run_workload(provider: OllamaProvider, case: dict, warmup_runs: int, measured_runs: int) -> list[dict]:
    """Execute warm-up and measured inference requests for one benchmark workload."""

    case_name = case["name"]

    print("\n" + "-" * 65)
    print(f"WORKLOAD: {case_name.upper()}")
    print("-" * 65)

    # Construct the inference request.
    request = GenerationRequest(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=case["prompt"],
        temperature=TEMPERATURE,
        max_tokens=case["max_tokens"]
    )

    records = []

    # Define both experiment phases.
    phases = (
        ("warmup", warmup_runs),
        ("measurement", measured_runs)
    )

    # Execute both experiment phases.
    for phase, repetitions in phases:
        print(f"\nPhase: {phase}")

        for repetition in range(1, repetitions + 1):
            result = provider.generate_stream(request)

            # Convert the result to a measurement record.
            record = create_measurement_record(
                case_name=case_name,
                phase=phase,
                repetition=repetition,
                result=result
            )
            records.append(record)

            # Console output is outside the timed generate_stream() operation.
            latency = format_metric(result.client_latency_seconds, "s")
            first_chunk = format_metric(result.time_to_first_chunk_seconds, "s")
            throughput = format_metric(result.completion_tokens_per_second, " tokens/s")

            print(
                f"Run {repetition}/{repetitions} | "
                f"Latency: {latency} | "
                f"First chunk: {first_chunk} | "
                f"Completion: {throughput} | "
                f"Tokens: {result.completion_tokens}"
            )

    return records


# 7. PRINT WORKLOAD SUMMARY
def print_workload_summary(case_name: str, summary: dict) -> None:
    """Display the primary median measurements for a completed workload."""

    print(f"\n{case_name.upper()} SUMMARY")

    metrics = (
        (
            "Client latency",
            "client_latency_seconds",
            "s"
        ),
        (
            "Time to first chunk",
            "time_to_first_chunk_seconds",
            "s"
        ),
        (
            "Prompt throughput (observed ratio)",
            "prompt_tokens_per_second",
            " tokens/s"
        ),
        (
            "Completion throughput",
            "completion_tokens_per_second",
            " tokens/s"
        ),
        (
            "Completion tokens",
            "completion_tokens",
            ""
        )
    )

    for label, key, unit in metrics:
        value = summary[key]["median"]
        print(f"Median {label}: {format_metric(value, unit)}")

    p95 = summary["client_latency_seconds"]["p95"]
    print(f"p95 client latency: {format_metric(p95, 's')}")


# 8. MAIN BENCHMARK EXECUTION
def main() -> None:
    args = parse_arguments()
    run_id = uuid4().hex[:12]
    started_at = datetime.now(timezone.utc).isoformat()
    all_records = []
    workload_summaries = {}

    total_requests = len(BENCHMARK_CASES) * (args.warmups + args.repetitions)

    print("=" * 65)
    print("MODELMATRIX - INFERENCE BENCHMARK")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Model: {MODEL}")
    print(f"Warm-ups: {args.warmups}")
    print(f"Measured repetitions: {args.repetitions}")
    print(f"Total requests: {total_requests}")

    # Collect the initial runtime metadata.
    runtime_version = get_runtime_metadata("api/version")
    installed_models = get_runtime_metadata("api/tags")
    loaded_models_before = get_runtime_metadata("api/ps")

    # Initialize the inference provider.
    with OllamaProvider(base_url=BASE_URL, model=MODEL, timeout=300.0) as provider:
        for case in BENCHMARK_CASES:
            records = run_workload(
                provider=provider,
                case=case,
                warmup_runs=args.warmups,
                measured_runs=args.repetitions
            )

            # Preserve both experiment phases.
            all_records.extend(records)

            # Benchmark module automatically excludes warm-ups from its calculations.
            summary = summarize_workload(records)
            workload_summaries[case["name"]] = summary

    # Collect final runtime metadata.
    loaded_models_after = get_runtime_metadata("api/ps")
    completed_at = datetime.now(timezone.utc).isoformat()


    # 9. BUILD THE BENCHMARK ARTIFACT
    artifact = {
        "schema_version": "1.0.0",
        "artifact_type": "benchmark_run",
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "runtime": {
            "name": "ollama",
            "base_url": BASE_URL,
            "model": MODEL,
            "version": runtime_version,
            "installed_models": installed_models,
            "loaded_models_before": loaded_models_before,
            "loaded_models_after": loaded_models_after
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine()
        },
        "benchmark_config": {
            "temperature": TEMPERATURE,
            "system_prompt": SYSTEM_PROMPT,
            "warmup_runs_per_workload": args.warmups,
            "measured_runs_per_workload": args.repetitions,
            "concurrency": 1,
            "streaming": True,
            "cache_policy": "runtime_default",
            "min_percentile_samples": MIN_PERCENTILE_SAMPLES
        },
        "workloads": BENCHMARK_CASES,
        "summaries": workload_summaries,
        "measurements": all_records
    }


    # Save the benchmark artifact.
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = (ARTIFACTS_DIR / f"{run_id}.json")

    # Exclusive creation prevents an existing experiment artifact from being overwritten.
    with artifact_path.open("x", encoding="utf-8") as file:
        json.dump(
            artifact,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


    # 10. PRINT FINAL RESULTS
    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETE")
    print("=" * 65)

    for case_name, summary in workload_summaries.items():
        print_workload_summary(case_name, summary)

    print(f"\nSaved artifact: {artifact_path}")


if __name__ == "__main__":
    main()
