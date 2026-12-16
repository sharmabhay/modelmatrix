import pytest

from modelmatrix.benchmarking.metrics import (
    nearest_rank_percentile,
    summarize_metric,
    create_measurement_record,
    summarize_workload,
    calculate_gpu_memory_fraction,
)
from modelmatrix.inference.provider import GenerationResult

def test_nearest_rank_percentile():
    """Verify percentile calculations using a known collection of 20 observations."""

    values = list(range(20, 0, -1))

    assert nearest_rank_percentile(values, 50) == 10
    assert nearest_rank_percentile(values, 90) == 18
    assert nearest_rank_percentile(values, 95) == 19
    assert nearest_rank_percentile(values, 100) == 20

    assert values[0] == 20

def test_nearest_rank_percentile_rejects_invalid_input():
    with pytest.raises(ValueError, match="empty data"):
        nearest_rank_percentile([], 95)
    with pytest.raises(ValueError, match="'percentile' must"):
        nearest_rank_percentile([1, 2, 3], 0)
    with pytest.raises(ValueError, match="'percentile' must"):
        nearest_rank_percentile([1, 2, 3], 101)

def test_summarize_metric_handles_missing_values():
    summary = summarize_metric([2.0, None, 4.0])

    assert summary["sample_count"] == 2
    assert summary["missing_count"] == 1
    assert summary["minimum"] == 2.0
    assert summary["mean"] == 3.0
    assert summary["median"] == 3.0
    assert summary["maximum"] == 4.0

    empty_summary = summarize_metric([None, None])

    assert empty_summary["sample_count"] == 0
    assert empty_summary["missing_count"] == 2
    assert empty_summary["minimum"] is None
    assert empty_summary["mean"] is None
    assert empty_summary["median"] is None
    assert empty_summary["maximum"] is None

def test_summarize_metric_requires_enough_percentile_samples():
    small_sample = summarize_metric(
        [1, 2, 3, 4, 5],
        include_percentiles=True,
    )

    assert small_sample["p90"] is None
    assert small_sample["p95"] is None

    larger_sample = summarize_metric(
        list(range(1, 21)),
        include_percentiles=True,
    )

    assert larger_sample["p90"] == 18
    assert larger_sample["p95"] == 19

def test_create_measurement_record():
    """Verify that inference measurements and derived throughput values are correctly preserved."""

    result = GenerationResult(
        text="Test response",
        client_latency_seconds=2.0,
        total_duration_seconds=1.9,
        load_duration_seconds=0.1,
        prompt_tokens=20,
        prompt_duration_seconds=0.2,
        completion_tokens=30,
        completion_duration_seconds=1.5,
        time_to_first_chunk_seconds=0.4,
        chunk_interarrival_seconds=(
            0.1,
            0.2,
            0.3,
        ),
        chunk_count=4,
        cached_prompt_tokens=5,
        done_reason="stop",
    )

    record = create_measurement_record(
        case_name="short",
        phase="measurement",
        repetition=1,
        result=result,
    )

    assert record["workload"] == "short"
    assert record["phase"] == "measurement"
    assert record["repetition"] == 1
    assert record["generated_text"] == "Test response"
    assert record["client_latency_seconds"] == 2.0
    assert record["prompt_tokens_per_second"] == (pytest.approx(100.0))
    assert record["completion_tokens_per_second"] == (pytest.approx(20.0))
    assert record["chunk_count"] == 4
    assert record["chunk_interarrival_seconds"] == [0.1, 0.2, 0.3]
    assert record["median_chunk_interval_seconds"] == (pytest.approx(0.2))
    assert record["cached_prompt_tokens"] == 5
    assert record["uncached_prompt_tokens"] == 15
    assert record["prompt_cache_hit_ratio"] == (0.25)
    assert record["uncached_prompt_tokens_per_second"] == (pytest.approx(75.0))
    assert record["done_reason"] == "stop"

def test_summarize_workload_excludes_warmups():
    """Verify that warm-up latency does not influence the measured workload statistics."""

    records = [
        {
            "phase": "warmup",
            "client_latency_seconds": 20.0,
        },
        {
            "phase": "measurement",
            "client_latency_seconds": 2.0,
        },
        {
            "phase": "measurement",
            "client_latency_seconds": 3.0,
        },
        {
            "phase": "measurement",
            "client_latency_seconds": 4.0,
        },
    ]

    summary = summarize_workload(records)
    latency = summary["client_latency_seconds"]

    assert summary["sample_count"] == 3

    assert latency["sample_count"] == 3
    assert latency["minimum"] == 2.0
    assert latency["mean"] == 3.0
    assert latency["median"] == 3.0
    assert latency["maximum"] == 4.0

def test_summarize_workload_requires_measured_results():
    records = [
        {
            "phase": "warmup",
            "client_latency_seconds": 5.0,
        }
    ]
    with pytest.raises(ValueError, match="At least one measured result",):
        summarize_workload(records)

def test_calculate_gpu_memory_fraction():
    assert calculate_gpu_memory_fraction(
        {
            "size": 1000,
            "size_vram": 390,
        }
    ) == pytest.approx(0.39)
    assert calculate_gpu_memory_fraction(
        {
            "size": 1000,
            "size_vram": 1000,
        }
    ) == pytest.approx(1.0)
    assert calculate_gpu_memory_fraction(
        {
            "size": 1000,
            "size_vram": 0,
        }
    ) == pytest.approx(0.0)

    assert calculate_gpu_memory_fraction(
        {
            "size": 0,
            "size_vram": 0,
        }
    ) is None
    assert calculate_gpu_memory_fraction(
        {
            "size": 1000,
            "size_vram": 1200,
        }
    ) is None
    assert calculate_gpu_memory_fraction({}) is None
