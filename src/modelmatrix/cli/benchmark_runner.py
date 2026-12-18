import json
import platform
import httpx
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from modelmatrix.inference.provider import (
    GenerationRequest,
    OllamaProvider
)
from modelmatrix.benchmarking.metrics import (
    MIN_PERCENTILE_SAMPLES,
    create_measurement_record,
    summarize_workload,
    calculate_gpu_memory_fraction
)
from modelmatrix.cli.arguments import parse_benchmark_arguments

# 1. BENCHMARK CONFIGURATION
BASE_URL = "http://127.0.0.1:11434"
ARTIFACTS_DIR = Path("artifacts/benchmark_runs")

TEMPERATURE = 0.0

SYSTEM_PROMPT = """
You are an AI systems engineering assistant.

Answer the user's question accurately and directly.
Follow the requested response length.
Avoid unnecessary introductory commentary.
""".strip()


# 2. COMPLETION LENGTH WORKLOADS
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


# 3. PROMPT LENGTH WORKLOADS
CONTEXT_SENTENCE = "The system stores historical measurements for later statistical analysis. "
FIXED_QUESTION = "\nReturn only the result of 6 multiplied by 7."
PROMPT_LENGTH_CASES = [
    {
        "name": "prompt_short",
        "prompt": (CONTEXT_SENTENCE * 2) + FIXED_QUESTION,
        "max_tokens": 16
    },
    {
        "name": "prompt_medium",
        "prompt": (CONTEXT_SENTENCE * 15) + FIXED_QUESTION,
        "max_tokens": 16
    },
    {
        "name": "prompt_long",
        "prompt": (CONTEXT_SENTENCE * 60) + FIXED_QUESTION,
        "max_tokens": 16
    }
]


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


# 5. MODEL MEMORY PLACEMENT SNAPSHOT
def get_model_memory_placement(model_name: str) -> dict:
    """
    Retrieve the selected model's currently reported memory placement.
    This is a snapshot, not continuous GPU monitoring.
    """

    running_models = get_runtime_metadata("api/ps")
    loaded_model = next(
        (
            model
            for model in running_models.get("models", [])
            if (model.get("name") == model_name or model.get("model") == model_name)
        ),
        {}
    )

    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "loaded_model": loaded_model,
        "gpu_memory_fraction": calculate_gpu_memory_fraction(loaded_model),
        "snapshot": running_models
    }


# 6. FORMAT OPTIONAL NUMERIC METRICS
def format_metric(
    value: float | int | None,
    unit: str = ""
) -> str:
    """Format a metric for console output without attempting to format missing values."""

    if value is None:
        return "unavailable"

    return f"{value:.3f}{unit}"


# 7. EXECUTE AN INDIVIDUAL WORKLOAD
def run_workload(provider: OllamaProvider, case: dict, warmup_runs: int, measured_runs: int, context_length: int, think: bool | None) -> list[dict]:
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
        max_tokens=case["max_tokens"],
        context_length=context_length,
        think=think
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
                f"Tokens: {result.completion_tokens} | "
                f"Stop: {result.done_reason}"
            )

    return records


# 8. PRINT WORKLOAD SUMMARY
def print_workload_summary(case_name: str, summary: dict, placement: dict) -> None:
    """Display the primary median measurements and runtime memory placement for a completed workload."""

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
            "Prompt tokens",
            "prompt_tokens",
            ""
        ),
        (
            "Prompt throughput (observed ratio)",
            "prompt_tokens_per_second",
            " tokens/s"
        ),
        (
            "Uncached prompt throughput",
            "uncached_prompt_tokens_per_second",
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

    cache_hit_ratio = summary["prompt_cache_hit_ratio"]["median"]
    cache_percentage = (cache_hit_ratio * 100 if cache_hit_ratio is not None else None)
    print(f"Median prompt cache hit ratio: {format_metric(cache_percentage, '%')}")

    p95 = summary["client_latency_seconds"]["p95"]
    print(f"p95 client latency: {format_metric(p95, 's')}")

    gpu_fraction = placement.get("gpu_memory_fraction")
    gpu_percentage = (gpu_fraction * 100 if gpu_fraction is not None else None)
    print(f"GPU memory placement: {format_metric(gpu_percentage, '%')}")

    actual_context = placement.get("loaded_model", {}).get("context_length")
    print(f"Reported context length: {actual_context}")

    print(f"Length-limit stops: {summary['length_limit_count']}")
    print(f"Unknown stop reasons: {summary['unknown_done_reason_count']}")
    print(f"Empty responses: {summary['empty_response_count']}")


# 9. MAIN BENCHMARK EXECUTION
def main(argv: list[str] | None = None) -> None:
    args = parse_benchmark_arguments(argv)
    cases = (BENCHMARK_CASES if args.suite == "completion" else PROMPT_LENGTH_CASES)

    run_id = uuid4().hex[:12]
    started_at = datetime.now(timezone.utc).isoformat()
    all_records = []
    workload_summaries = {}
    workload_runtime = {}

    total_requests = len(cases) * (args.warmups + args.repetitions)

    print("=" * 65)
    print("MODELMATRIX - INFERENCE BENCHMARK")
    print("=" * 65)

    print(f"Run ID: {run_id}")
    print(f"Model: {args.model}")
    print(f"Context length: {args.context_length}")
    print(f"Thinking: {args.think}")
    print(f"Workload suite: {args.suite}")
    print(f"Warm-ups: {args.warmups}")
    print(f"Measured repetitions: {args.repetitions}")
    print(f"Total requests: {total_requests}")

    # Collect the initial runtime metadata.
    runtime_version = get_runtime_metadata("api/version")
    installed_models = get_runtime_metadata("api/tags")
    loaded_models_before = get_runtime_metadata("api/ps")

    # Initialize the inference provider.
    with OllamaProvider(base_url=BASE_URL, model=args.model, timeout=300.0) as provider:
        for case in cases:
            records = run_workload(
                provider=provider,
                case=case,
                warmup_runs=args.warmups,
                measured_runs=args.repetitions,
                context_length=args.context_length,
                think=args.think
            )

            # Preserve both experiment phases.
            all_records.extend(records)

            case_name = case["name"]

            # Benchmark module automatically excludes warm-ups from its calculations.
            workload_summaries[case_name] = summarize_workload(records)

            # Capture memory placement after each workload outside the timed inference requests.
            workload_runtime[case_name] = get_model_memory_placement(args.model)

    # Collect final runtime metadata.
    loaded_models_after = get_runtime_metadata("api/ps")
    completed_at = datetime.now(timezone.utc).isoformat()


    # 10. CONSTRUCT THE BENCHMARK ARTIFACT
    artifact = {
        "schema_version": "2.0.0",
        "artifact_type": "benchmark_run",
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "runtime": {
            "name": "ollama",
            "base_url": BASE_URL,
            "model": args.model,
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
            "context_length": args.context_length,
            "think": args.think,
            "suite": args.suite,
            "warmup_runs_per_workload": args.warmups,
            "measured_runs_per_workload": args.repetitions,
            "concurrency": 1,
            "streaming": True,
            "cache_policy": "runtime_default",
            "min_percentile_samples": MIN_PERCENTILE_SAMPLES
        },
        "workloads": cases,
        "workload_runtime": workload_runtime,
        "summaries": workload_summaries,
        "measurements": all_records
    }


    # 11. SAVE THE BENCHMARK ARTIFACT
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = (ARTIFACTS_DIR / f"{run_id}.json")
    with artifact_path.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, indent=4, ensure_ascii=False, allow_nan=False)


    # 12. PRINT FINAL RESULTS
    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETE")
    print("=" * 65)

    for case_name, summary in workload_summaries.items():
        print_workload_summary(
            case_name=case_name,
            summary=summary,
            placement=workload_runtime[case_name]
        )

    print(f"\nSaved artifact: {artifact_path}")


if __name__ == "__main__":
    main()
