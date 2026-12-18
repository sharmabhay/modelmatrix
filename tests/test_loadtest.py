import httpx
import pytest
from threading import Barrier
from time import perf_counter

from modelmatrix.serve.loadtest import (
    execute_requests,
    send_request,
    summarize_loadtest,
)

def make_record(
    success: bool = True,
    status: int = 200,
    tokens: int | None = 10,
    latency: float = 1.0
) -> dict:
    """Create a simulated load-test result."""

    return {
        "repetition": 1,
        "start_offset_seconds": 0.0,
        "client_latency_seconds": latency,
        "status_code": status,
        "success": success,
        "error": None if success else f"http_{status}",
        "prompt_tokens": 5 if success else None,
        "completion_tokens": tokens if success else None,
        "provider_latency_seconds": 0.9 if success else None,
        "handler_latency_seconds": 0.95 if success else None,
        "done_reason": "stop" if success else None,
    }

def test_summarize_loadtest():
    records = (
        make_record(tokens=10),
        make_record(tokens=20),
        make_record(success=False, status=503),
    )
    summary = summarize_loadtest(records, 2.0)

    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["success_rate"] == pytest.approx(2 / 3)
    assert summary["successful_requests_per_second"] == 1.0
    assert summary["total_completion_tokens"] == 30
    assert summary["aggregate_completion_tokens_per_second"] == 15.0
    assert summary["status_counts"] == {
        "200": 2,
        "503": 1,
    }

def test_summarize_loadtest_handles_missing_tokens():
    missing = summarize_loadtest(
        (make_record(tokens=None),),
        1.0,
    )

    assert missing["total_completion_tokens"] is None
    assert missing["aggregate_completion_tokens_per_second"] is None

    failed = summarize_loadtest(
        (make_record(success=False, status=503),),
        1.0,
    )

    assert failed["success_rate"] == 0.0
    assert failed["successful_latency_seconds"] is None

def test_send_request_records_http_failure():
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    with httpx.Client(base_url="http://test", transport=transport) as client:
        result = send_request(
            client,
            {"prompt": "Hello"},
            1,
            perf_counter(),
        )

    assert result["success"] is False
    assert result["status_code"] == 503
    assert result["error"] == "http_503"

def test_execute_requests_concurrently():
    barrier = Barrier(2)

    def handler(request: httpx.Request):
        barrier.wait(timeout=5)

        return httpx.Response(
            200,
            json={
                "request_id": "test",
                "model": "test-model",
                "text": "Hello",
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "completion_tokens_per_second": 10.0,
                "provider_latency_seconds": 0.2,
                "handler_latency_seconds": 0.3,
                "done_reason": "stop",
            },
        )

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        records, elapsed = execute_requests(
            client=client,
            payload={"prompt": "Hello"},
            request_count=2,
            concurrency=2,
        )

    assert len(records) == 2
    assert all(record["success"] for record in records)
    assert elapsed > 0
