import json
import httpx
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from modelmatrix.benchmarking.metrics import summarize_metric
from modelmatrix.cli.arguments import parse_loadtest_arguments
from modelmatrix.serve.api import GenerateResponse

# ==========================================
# 1. SINGLE-REQUEST EXECUTION
# ==========================================

def send_request(client: httpx.Client, payload: dict, repetition: int, experiment_start: float) -> dict:
    """Execute one HTTP request and record its outcome."""

    started = perf_counter()
    record = {
        "repetition": repetition,
        "start_offset_seconds": started - experiment_start,
        "client_latency_seconds": None,
        "status_code": None,
        "success": False,
        "error": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "provider_latency_seconds": None,
        "handler_latency_seconds": None,
        "done_reason": None
    }

    try:
        response = client.post("/generate", json=payload)
        record["status_code"] = response.status_code
        if not response.is_success:
            record["error"] = f"http_{response.status_code}"
            return record

        result = GenerateResponse.model_validate(response.json())
        record.update(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            provider_latency_seconds=result.provider_latency_seconds,
            handler_latency_seconds=result.handler_latency_seconds,
            done_reason=result.done_reason
        )
        if not result.text.strip():
            record["error"] = "empty_response"
            return record

        record["success"] = True
    except httpx.TimeoutException:
        record["error"] = "timeout"
    except httpx.RequestError:
        record["error"] = "connection_error"
    except ValueError:
        record["error"] = "invalid_response"
    finally:
        record["client_latency_seconds"] = perf_counter() - started

    return record


# ==========================================
# 2. CONCURRENT REQUEST ORCHESTRATION
# ==========================================

def execute_requests(client: httpx.Client, payload: dict, request_count: int, concurrency: int) -> tuple[tuple[dict, ...], float]:
    """Execute requests using a bounded thread pool."""

    if request_count <= 0:
        raise ValueError("Request count must be positive.")
    if not 1 <= concurrency <= request_count:
        raise ValueError("Invalid concurrency.")

    started = perf_counter()

    def execute(repetition: int) -> dict:
        return send_request(
            client,
            payload,
            repetition,
            started
        )

    # Each worker sends its next request only after its previous request completes
    # which creates a closed-loop workload.
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        records = tuple(executor.map(execute, range(1, request_count + 1)))

    elapsed = perf_counter() - started

    return records, elapsed


# ==========================================
# 3. METRIC AGGREGATION
# ==========================================

def summarize_loadtest(records: tuple[dict, ...], elapsed_seconds: float) -> dict:
    """Calculate latency, throughput and reliability metrics."""

    if not records or elapsed_seconds <= 0:
        raise ValueError("Cannot summarize an empty load test.")

    successes = tuple(record for record in records if record["success"])
    failures = len(records) - len(successes)

    # Convert dataclass summaries to dictionaries when necessary.
    def metric_summary(samples: tuple[dict, ...], field: str) -> dict | None:
        if not samples:
            return None

        summary = summarize_metric(
            [sample[field] for sample in samples],
            include_percentiles=True
        )
        if is_dataclass(summary):
            return asdict(summary)

        return summary

    # Avoid reporting a misleading token-throughput value when completion token counts are missing.
    token_counts = [record["completion_tokens"] for record in successes]
    complete_token_data = (bool(token_counts) and all(count is not None for count in token_counts))
    total_completion_tokens = (sum(token_counts) if complete_token_data else None)

    return {
        "request_count": len(records),
        "successful_requests": len(successes),
        "failed_requests": failures,
        "success_rate": len(successes) / len(records),
        "failure_rate": failures / len(records),
        "elapsed_seconds": elapsed_seconds,
        "attempted_requests_per_second": len(records) / elapsed_seconds,
        "successful_requests_per_second": len(successes) / elapsed_seconds,
        "total_completion_tokens": total_completion_tokens,
        "aggregate_completion_tokens_per_second": (
            total_completion_tokens / elapsed_seconds
            if total_completion_tokens is not None
            else None
        ),
        "status_counts": dict(
            Counter(
                str(record["status_code"])
                if record["status_code"] is not None
                else "no_response"
                for record in records
            )
        ),
        "error_counts": dict(
            Counter(
                record["error"]
                for record in records
                if record["error"] is not None
            )
        ),
        "length_limited_responses": sum(record["done_reason"] == "length" for record in successes),
        "client_latency_seconds": metric_summary(records, "client_latency_seconds"),
        "successful_latency_seconds": metric_summary(successes, "client_latency_seconds"),
        "provider_latency_seconds": metric_summary(successes, "provider_latency_seconds"),
        "handler_latency_seconds": metric_summary(successes, "handler_latency_seconds")
    }


# ==========================================
# 4. LOAD-TEST ORCHESTRATION
# ==========================================

def main(argv: list[str] | None = None) -> None:
    """Execute a reproducible inference server load test."""

    args = parse_loadtest_arguments(argv)
    run_id = uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "prompt": "What is a KV-cache? Explain in a single sentence.",
        "temperature": 0.0,
        "max_tokens": args.max_tokens
    }

    # Reuse HTTP connections so repeated connection establishment does not
    # unnecessarily distort the latency measurements.
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)

    with httpx.Client(base_url=args.service_url, timeout=args.timeout, limits=limits, trust_env=False) as client:
        health_response = client.get("/health")
        health_response.raise_for_status()
        server_metadata = health_response.json()

        # Warmup requests are intentionally excluded from the measured workload
        # and aggregate performance metrics.
        for repetition in range(1, args.warmups + 1):
            warmup = send_request(
                client,
                payload,
                repetition,
                perf_counter()
            )
            if not warmup["success"]:
                raise RuntimeError(f"Warmup failed: {warmup['error']}")

        records, elapsed = execute_requests(
            client=client,
            payload=payload,
            request_count=args.requests,
            concurrency=args.concurrency
        )

    summary = summarize_loadtest(records, elapsed)


    # ==========================================
    # 5. EXPERIMENT PERSISTENCE
    # ==========================================

    artifact = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "created_at": created_at,
        "server": server_metadata,
        "configuration": vars(args),
        "payload": payload,
        "summary": summary,
        "results": records
    }

    directory = Path("artifacts/loadtest_runs")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.json"

    # Exclusive creation prevents accidental artifact overwrites.
    with path.open("x", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2, allow_nan=False)


    # ==========================================
    # 6. CONSOLE REPORTING
    # ==========================================

    print(f"Run ID: {run_id}")
    print(f"Model: {server_metadata['model']}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Requests: {args.requests}")
    print(f"Success rate: {summary['success_rate']:.1%}")
    print(f"Successful requests/s: {summary['successful_requests_per_second']:.2f}")

    token_throughput = summary["aggregate_completion_tokens_per_second"]
    if token_throughput is not None:
        print(f"Aggregate completion tokens/s: {token_throughput:.2f}")

    print(f"Saved artifact: {path}")


if __name__ == "__main__":
    main()
