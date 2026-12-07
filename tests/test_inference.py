import json
import httpx
import pytest

from modelmatrix.inference import (
    GenerationRequest,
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
        )
        result = provider.generate(request)
    finally:
        provider.close()

    assert result.text == "4"
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 1
    assert result.total_duration_seconds == pytest.approx(1.0)
    assert result.load_duration_seconds == pytest.approx(0.2)
    assert result.prompt_eval_duration_seconds == pytest.approx(0.3)
    assert result.eval_duration_seconds == pytest.approx(0.1)
    assert result.tokens_per_second == pytest.approx(10.0)
    assert result.client_latency_seconds >= 0

    assert captured_request["url"].endswith("/api/chat")

    payload = captured_request["payload"]

    assert payload["model"] == "gemma3:4b"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["num_predict"] == 64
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
    assert result.tokens_per_second is None
