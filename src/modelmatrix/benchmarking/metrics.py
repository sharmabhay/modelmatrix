from __future__ import annotations # must be at the top of the file for forward references to work
import math
import statistics

from modelmatrix.inference.provider import GenerationResult

# ==========================================
# 1. BENCHMARK REPORTING CONFIGURATION
# ==========================================

MIN_PERCENTILE_SAMPLES = 20


# ==========================================
# 2. NEAREST-RANK PERCENTILE
# ==========================================

def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """
    Calculate a percentile using the nearest-rank method (p/100 * n) where p is the requested percentile and n is the number of observations (sample size).
    The requested percentile must be in the interval (0, 100].
    The original list is not modified.
    """

    if not values:
        raise ValueError("Cannot calculate a percentile from empty data.")
    if not 0 < percentile <= 100:
        raise ValueError("'percentile' must be greater than 0 and at most 100.")

    # Sort the observations in ascending order and calculate the one-based rank.
    ordered = sorted(values)
    rank = math.ceil((percentile / 100) * len(ordered))

    return ordered[rank - 1]


# ==========================================
# 3. INDIVIDUAL METRIC SUMMARY
# ==========================================

def summarize_metric(
        values: list[float | int | None],
        include_percentiles: bool = False
    ) -> dict:
    """
    Calculate descriptive statistics for a metric.
    Missing observations are excluded rather than treated as zero.
    Both valid and missing observation counts are retained.
    """

    valid_values = [value for value in values if value is not None]
    sample_count = len(valid_values)
    summary = {
        "sample_count": sample_count,
        "missing_count": len(values) - sample_count,
        "minimum": (min(valid_values) if valid_values else None),
        "mean": (statistics.mean(valid_values) if valid_values else None),
        "median": (statistics.median(valid_values) if valid_values else None),
        "maximum": (max(valid_values) if valid_values else None)
    }

    # Optional tail latency statistics.
    if include_percentiles:
        summary["p90"] = None
        summary["p95"] = None

        if sample_count >= MIN_PERCENTILE_SAMPLES:
            summary["p90"] = nearest_rank_percentile(valid_values, 90)
            summary["p95"] = nearest_rank_percentile(valid_values, 95)

    return summary


# ==========================================
# 4. CREATE AN INDIVIDUAL MEASUREMENT RECORD
# ==========================================

def create_measurement_record(case_name: str, phase: str, repetition: int, result: GenerationResult) -> dict:
    """Convert one inference result into a JSON-compatible benchmark measurement record."""

    # Calculate the median interval between streamed content chunks for this individual request.
    # A request with fewer than two content chunks cannot have an inter-chunk interval.
    median_chunk_interval = (statistics.median(result.chunk_interarrival_seconds) if result.chunk_interarrival_seconds else None)

    return {
        "workload": case_name,
        "phase": phase,
        "repetition": repetition,
        "generated_text": result.text,
        "client_latency_seconds": result.client_latency_seconds,
        "time_to_first_chunk_seconds": result.time_to_first_chunk_seconds,
        "chunk_count": result.chunk_count,
        "chunk_interarrival_seconds": list(result.chunk_interarrival_seconds),
        "median_chunk_interval_seconds": median_chunk_interval,
        "total_duration_seconds": result.total_duration_seconds,
        "load_duration_seconds": result.load_duration_seconds,
        "prompt_tokens": result.prompt_tokens,
        "prompt_duration_seconds": result.prompt_duration_seconds,
        "prompt_tokens_per_second": result.prompt_tokens_per_second,
        "completion_tokens": result.completion_tokens,
        "completion_duration_seconds": result.completion_duration_seconds,
        "completion_tokens_per_second": result.completion_tokens_per_second,
        "cached_prompt_tokens": result.cached_prompt_tokens,
        "uncached_prompt_tokens": result.uncached_prompt_tokens,
        "prompt_cache_hit_ratio": result.prompt_cache_hit_ratio,
        "uncached_prompt_tokens_per_second": result.uncached_prompt_tokens_per_second,
        "done_reason": result.done_reason
    }


# ==========================================
# 5. AGGREGATE WORKLOAD MEASUREMENTS
# ==========================================

def summarize_workload(measurements: list[dict]) -> dict:
    """
    Summarize the measurements for a single workload.
    Warm-up requests are excluded from the statistics.
    Missing optional measurements are handled independently for each metric.
    """

    # Exclude warm-up requests.
    measured_records = [record for record in measurements if record["phase"] == "measurement"]
    if not measured_records:
        raise ValueError("At least one measured result is required.")

    # Define metrics to aggregate.
    metrics = (
        "client_latency_seconds",
        "time_to_first_chunk_seconds",
        "total_duration_seconds",
        "load_duration_seconds",
        "prompt_tokens",
        "prompt_duration_seconds",
        "prompt_tokens_per_second",
        "completion_tokens",
        "completion_duration_seconds",
        "completion_tokens_per_second",
        "chunk_count",
        "median_chunk_interval_seconds",
        "cached_prompt_tokens",
        "uncached_prompt_tokens",
        "prompt_cache_hit_ratio",
        "uncached_prompt_tokens_per_second"
    )

    # Report tail latency for request latency and time to first content chunk.
    latency_metrics = {
        "client_latency_seconds",
        "time_to_first_chunk_seconds"
    }

    # Calculate workload statistics.
    summary = {
        "sample_count": len(measured_records)
    }

    for metric in metrics:
        values = [record.get(metric) for record in measured_records]

        summary[metric] = summarize_metric(values, include_percentiles=(metric in latency_metrics))
        summary["length_limit_count"] = sum(record.get("done_reason") == "length" for record in measured_records)
        summary["unknown_done_reason_count"] = sum(record.get("done_reason") is None for record in measured_records)
        summary["empty_response_count"] = sum(not record["generated_text"].strip() for record in measured_records if "generated_text" in record)

    return summary


# ==========================================
# 6. MODEL MEMORY PLACEMENT
# ==========================================

def calculate_gpu_memory_fraction(loaded_model: dict) -> float | None:
    """
    Calculate the fraction of reported model memory allocated to GPU memory.
    This is not GPU compute utilization.
    """

    total_size = loaded_model.get("size")
    gpu_size = loaded_model.get("size_vram")

    if (not isinstance(total_size, int) or isinstance(total_size, bool) or not isinstance(gpu_size, int) or isinstance(gpu_size, bool)):
        return None
    if total_size <= 0:
        return None
    if not 0 <= gpu_size <= total_size:
        return None

    return gpu_size / total_size
