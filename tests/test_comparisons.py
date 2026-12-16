import pytest
from copy import deepcopy

from modelmatrix.benchmarking.comparisons import (
    compare_benchmarks,
    validate_comparable_runs,
)

@pytest.fixture
def benchmark_artifact():
    summary = {
        key: {"median": value}
        for key, value in {
            "client_latency_seconds": 2.0,
            "time_to_first_chunk_seconds": 0.2,
            "completion_tokens": 30,
            "completion_tokens_per_second": 20.0,
            "uncached_prompt_tokens_per_second": 100.0,
            "prompt_cache_hit_ratio": 0.5,
        }.items()
    }
    summary["client_latency_seconds"]["p95"] = None
    summary["length_limit_count"] = 0
    summary["empty_response_count"] = 0

    return {
        "schema_version": "2.0.0",
        "artifact_type": "benchmark_run",
        "run_id": "test-run",
        "runtime": {
            "name": "ollama",
            "model": "gemma3:4b",
            "version": {
                "version": "test-version",
            },
            "installed_models": {
                "models": [
                    {
                        "name": "gemma3:4b",
                        "digest": "test-digest",
                    }
                ]
            },
        },
        "environment": {
            "platform": "test-platform"
        },
        "benchmark_config": {
            "temperature": 0.0,
            "context_length": 2048,
            "think": None,
            "measured_runs_per_workload": 5,
        },
        "workloads": [
            {
                "name": "short",
                "prompt": "Test prompt",
                "max_tokens": 48,
            }
        ],
        "summaries": {
            "short": summary,
        },
        "workload_runtime": {
            "short": {
                "gpu_memory_fraction": 0.39,
                "loaded_model": {
                    "context_length": 2048,
                },
            }
        },
    }

def test_compare_benchmarks(benchmark_artifact):
    candidate = deepcopy(benchmark_artifact)
    candidate["run_id"] = "candidate-run"
    candidate["runtime"]["model"] = "mistral:7b"
    candidate["summaries"]["short"]["completion_tokens_per_second"]["median"] = 15.0

    rows = compare_benchmarks([benchmark_artifact, candidate])

    assert len(rows) == 2
    assert rows[0]["model"] == "gemma3:4b"
    assert rows[1]["model"] == "mistral:7b"
    assert rows[0]["gpu_memory_fraction"] == pytest.approx(0.39)
    assert rows[1]["median_completion_tokens_per_second"] == pytest.approx(15.0)

def test_comparison_rejects_different_configurations(benchmark_artifact):
    candidate = deepcopy(benchmark_artifact)
    candidate["benchmark_config"]["temperature"] = 0.7

    with pytest.raises(ValueError, match="configurations do not match"):
        validate_comparable_runs([benchmark_artifact, candidate])

def test_context_comparison_allows_context_changes(benchmark_artifact):
    candidate = deepcopy(benchmark_artifact)
    candidate["benchmark_config"]["context_length"] = 1024
    candidate["workload_runtime"]["short"]["loaded_model"]["context_length"] = 1024

    with pytest.raises(ValueError, match="configurations do not match"):
        validate_comparable_runs(
            [benchmark_artifact, candidate],
            comparison_type="model",
        )

    rows = compare_benchmarks(
        [benchmark_artifact, candidate],
        comparison_type="context",
    )

    assert rows[0]["requested_context_length"] == 2048
    assert rows[1]["requested_context_length"] == 1024

    candidate["runtime"]["installed_models"]["models"][0]["digest"] = "different-digest"

    with pytest.raises(ValueError, match="matching model digests"):
        validate_comparable_runs(
            [benchmark_artifact, candidate],
            comparison_type="context",
        )
