import json
import httpx
import pytest
from unittest import result
from dataclasses import replace

from modelmatrix.inference.provider import (
    GenerationRequest,
    GenerationResult,
    OllamaProvider,
)

def test_generate_returns_text_and_metrics():
    """
    Verify that the provider:
    - Sends a valid Ollama chat request.
    - Extracts generated text.
    - Converts nanoseconds to seconds.
    - Captures token usage.
    """

    captured_request = {}
    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["payload"] = json.loads(request.content)

        return httpx.Response(
            200,
            json={
                "model": "gemma3:4b",
                "message": {
                    "role": "assistant",
                    "content": "4",
                },
                "done": True,
                "total_duration": 1_000_000_000,
                "load_duration": 200_000_000,
                "prompt_eval_count": 20,
                "prompt_eval_duration": 300_000_000,
                "eval_count": 1,
                "eval_duration": 100_000_000,
                "prompt_eval_cached_count": 5,
                "done_reason": "stop",
            },
        )

    transport = httpx.MockTransport(mock_handler)
    provider = OllamaProvider(
        model="gemma3:4b",
        transport=transport,
    )
    try:
        request = GenerationRequest(
            system_prompt="Solve the arithmetic question.",
            user_prompt="What is 2 + 2?",
            context_length=2048,
            think=False,
        )
        result = provider.generate(request)
    finally:
        provider.close()

    assert result.text == "4"
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 1
    assert result.total_duration_seconds == pytest.approx(1.0)
    assert result.load_duration_seconds == pytest.approx(0.2)
    assert result.prompt_duration_seconds == pytest.approx(0.3)
    assert result.completion_duration_seconds == pytest.approx(0.1)
    assert result.prompt_tokens_per_second == pytest.approx(20 / 0.3)
    assert result.completion_tokens_per_second == pytest.approx(10.0)
    assert result.client_latency_seconds >= 0
    assert result.cached_prompt_tokens == 5
    assert result.uncached_prompt_tokens == 15
    assert result.prompt_cache_hit_ratio == pytest.approx(0.25)
    assert result.uncached_prompt_tokens_per_second == pytest.approx(50)
    assert result.done_reason == "stop"

    assert captured_request["url"].endswith("/api/chat")

    payload = captured_request["payload"]

    assert payload["model"] == "gemma3:4b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["num_predict"] == 64
    assert payload["options"]["num_ctx"] == 2048
    assert payload["messages"][1]["content"] == "What is 2 + 2?"

def test_generate_rejects_missing_message_content():
    """The provider should reject responses that contain no generated assistant content."""

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": None,
                }
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(mock_handler))
    try:
        request = GenerationRequest(
            system_prompt="Solve the question.",
            user_prompt="What is 2 + 2?",
        )
        with pytest.raises(RuntimeError, match="no generated text"):
            provider.generate(request)
    finally:
        provider.close()

def test_generate_propagates_http_errors():
    """HTTP failures must not be treated as successful inference requests."""

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            text="Simulated Ollama server failure",
        )

    provider = OllamaProvider(transport=httpx.MockTransport(mock_handler))
    try:
        request = GenerationRequest(
            system_prompt="Solve the question.",
            user_prompt="What is 2 + 2?",
        )
        with pytest.raises(httpx.HTTPStatusError):
            provider.generate(request)
    finally:
        provider.close()

def test_generate_supports_missing_optional_metrics():
    """
    Some responses may not contain all performance fields.
    Generated text should still be usable when optional metrics are unavailable.
    """

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "4",
                }
            },
        )

    provider = OllamaProvider(transport=httpx.MockTransport(mock_handler))
    try:
        request = GenerationRequest(
            system_prompt="Solve the question.",
            user_prompt="What is 2 + 2?",
        )
        result = provider.generate(request)
    finally:
        provider.close()

    assert result.text == "4"
    assert result.total_duration_seconds is None
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.prompt_tokens_per_second is None

def test_generate_stream_collects_chunks_and_metrics():
    """Verify that streamed text is reconstructed correctly and that final server-side metrics are captured."""

    events = [
        {
            "message": {
                "role": "assistant",
                "content": "4",
            },
            "done": False,
        },
        {
            "message": {
                "role": "assistant",
                "content": ".75",
            },
            "done": False,
        },
        {
            "message": {
                "role": "assistant",
                "content": "",
            },
            "done": True,
            "total_duration": 500_000_000,
            "load_duration": 0,
            "prompt_eval_count": 20,
            "prompt_eval_duration": 100_000_000,
            "eval_count": 2,
            "eval_duration": 100_000_000,
            "prompt_eval_cached_count": 10,
            "done_reason": "stop",
        },
    ]

    response_body = "\n".join(
        json.dumps(event)
        for event in events
    ) + "\n"
    captured_payload = {}
    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            200,
            text=response_body,
            headers={
                "content-type": "application/x-ndjson"
            },
        )

    provider = OllamaProvider(
        model="gemma3:4b",
        transport=httpx.MockTransport(mock_handler),
    )
    try:
        request = GenerationRequest(
            system_prompt="Solve the arithmetic question.",
            user_prompt="What is 19 / 4?",
            context_length=1024,
            think=False,
        )
        result = provider.generate_stream(request)
    finally:
        provider.close()

    assert result.text == "4.75"
    assert result.chunk_count == 2
    assert result.time_to_first_chunk_seconds is not None
    assert result.time_to_first_chunk_seconds >= 0

    assert len(result.chunk_interarrival_seconds) == 1
    assert result.chunk_interarrival_seconds[0] >= 0
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 2
    assert result.prompt_duration_seconds == pytest.approx(0.1)
    assert result.completion_duration_seconds == pytest.approx(0.1)
    assert result.prompt_tokens_per_second == pytest.approx(200.0)
    assert result.completion_tokens_per_second == pytest.approx(20.0)
    assert result.cached_prompt_tokens == 10
    assert result.uncached_prompt_tokens == 10
    assert result.prompt_cache_hit_ratio == pytest.approx(0.5)
    assert result.uncached_prompt_tokens_per_second == pytest.approx(100)

    assert captured_payload["stream"] is True

def test_generate_stream_rejects_missing_final_event():
    """A stream without a final done=True event should not be treated as a successful inference request."""

    response_body = json.dumps(
        {
            "message": {
                "role": "assistant",
                "content": "Hello",
            },
            "done": False,
        }
    ) + "\n"
    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=response_body,
        )

    provider = OllamaProvider(transport=httpx.MockTransport(mock_handler))
    try:
        request = GenerationRequest(
            system_prompt="You are helpful.",
            user_prompt="Say hello.",
        )
        with pytest.raises(RuntimeError, match="without a final response event"):
            provider.generate_stream(request)
    finally:
        provider.close()

def test_cache_metrics_handle_missing_and_invalid_counts():
    result = GenerationResult(
        text="Test response",
        client_latency_seconds=1.0,
        total_duration_seconds=0.9,
        load_duration_seconds=0.1,
        prompt_tokens=20,
        prompt_duration_seconds=0.2,
        completion_tokens=10,
        completion_duration_seconds=0.6,
    )

    assert result.uncached_prompt_tokens is None
    assert result.prompt_cache_hit_ratio is None
    assert result.uncached_prompt_tokens_per_second is None

    invalid_result = replace(
        result,
        cached_prompt_tokens=25,
    )

    assert invalid_result.uncached_prompt_tokens is None
    assert invalid_result.prompt_cache_hit_ratio is None

    zero_duration_result = replace(
        result,
        cached_prompt_tokens=5,
        prompt_duration_seconds=0.0,
    )

    assert zero_duration_result.uncached_prompt_tokens == 15
    assert zero_duration_result.uncached_prompt_tokens_per_second is None
