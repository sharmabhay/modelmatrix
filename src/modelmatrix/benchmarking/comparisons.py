from __future__ import annotations # must be at the top of the file for forward references to work

# ==========================================
# 1. VALIDATE COMPARABLE EXPERIMENTS
# ==========================================

def validate_comparable_runs(
    artifacts: list[dict],
    comparison_type: str = "model"
) -> None:
    """
    Verify that benchmark artifacts share the required experimental settings.
    comparison_type="model":
        Compare different model configurations using the same requested context length.
    comparison_type="context":
        Compare context lengths for the same model and thinking configuration.
    """

    if len(artifacts) < 2:
        raise ValueError("At least two benchmark artifacts are required.")
    if comparison_type not in ("model", "context"):
        raise ValueError("'comparison_type' must be either model or context.")

    for artifact in artifacts:
        if (artifact.get("artifact_type") != "benchmark_run" or artifact.get("schema_version") != "2.0.0"):
            raise ValueError("Expected a version 2.0.0 benchmark artifact.")

    baseline = artifacts[0]
    baseline_config = baseline["benchmark_config"]
    baseline_runtime = baseline["runtime"]
    runtime_version = baseline_runtime["version"].get("version")
    if runtime_version is None:
        raise ValueError("Runtime version is unavailable.")

    # Identify allowed configuration changes.
    ignored_settings = ({"think"} if comparison_type == "model" else {"context_length"})

    # Thinking control can differ between model families which will be shown explicitly in the comparison output.
    baseline_controls = {key: value for key, value in baseline_config.items() if key not in ignored_settings}

    # Validate each candidate.
    for candidate in artifacts[1:]:
        candidate_config = candidate["benchmark_config"]

        candidate_controls = {key: value for key, value in candidate_config.items() if key not in ignored_settings}
        if candidate_controls != baseline_controls:
            raise ValueError("Benchmark configurations do not match.")

        if candidate["workloads"] != baseline["workloads"]:
            raise ValueError("Benchmark workloads do not match.")

        candidate_runtime = candidate["runtime"]
        if candidate_runtime["name"] != baseline_runtime["name"]:
            raise ValueError("Inference runtimes do not match.")
        if candidate_runtime["version"].get("version") != runtime_version:
            raise ValueError("Runtime versions do not match.")

        if candidate["environment"] != baseline["environment"]:
            raise ValueError("Host environment metadata does not match.")

        # Context experiments must keep the model fixed.
        if comparison_type == "context":
            if candidate_runtime["model"] != baseline_runtime["model"]:
                raise ValueError("Context comparison requires the same model.")

            baseline_digest = get_model_digest(baseline)
            candidate_digest = get_model_digest(candidate)
            if (baseline_digest is None or candidate_digest != baseline_digest):
                raise ValueError("Context comparison requires matching model digests.")


# ==========================================
# 2. IDENTIFY THE BENCHMARKED MODEL
# ==========================================

def get_model_digest(artifact: dict) -> str | None:
    """Retrieve the selected model's digest from theinstalled-model snapshot."""

    runtime = artifact["runtime"]
    selected_model = runtime["model"]
    installed_models = runtime.get("installed_models", {}).get("models", [])

    for model in installed_models:
        if (model.get("name") == selected_model or model.get("model") == selected_model):
            digest = model.get("digest")
            if isinstance(digest, str) and digest:
                return digest

    return None


# ==========================================
# 3. CONSTRUCT COMPARISON ROWS
# ==========================================

def compare_benchmarks(
    artifacts: list[dict],
    comparison_type: str = "model"
) -> list[dict]:
    """
    Extract comparable performance measurements from validated benchmark artifacts.
    Each output record represents one workload from one benchmark run.
    """

    validate_comparable_runs(artifacts, comparison_type=comparison_type)

    rows = []

    for artifact in artifacts:
        runtime = artifact["runtime"]
        config = artifact["benchmark_config"]
        placement = artifact.get("workload_runtime", {})

        for workload, summary in artifact["summaries"].items():
            workload_placement = placement.get(workload, {})
            loaded_model = workload_placement.get("loaded_model", {})

            rows.append(
                {
                    "run_id": artifact["run_id"],
                    "model": runtime["model"],
                    "model_digest": get_model_digest(artifact),
                    "workload": workload,
                    "requested_context_length": config["context_length"],
                    "actual_context_length": loaded_model.get("context_length"),
                    "think": config["think"],
                    "gpu_memory_fraction": workload_placement.get("gpu_memory_fraction"),
                    "median_latency_seconds": summary["client_latency_seconds"]["median"],
                    "median_first_chunk_seconds": summary["time_to_first_chunk_seconds"]["median"],
                    "median_completion_tokens": summary["completion_tokens"]["median"],
                    "median_completion_tokens_per_second": summary["completion_tokens_per_second"]["median"],
                    "median_uncached_prompt_tokens_per_second": summary["uncached_prompt_tokens_per_second"]["median"],
                    "median_cache_hit_ratio": summary["prompt_cache_hit_ratio"]["median"],
                    "p95_latency_seconds": summary["client_latency_seconds"]["p95"],
                    "length_limit_count": summary["length_limit_count"],
                    "empty_response_count": summary["empty_response_count"]
                }
            )

    return rows
