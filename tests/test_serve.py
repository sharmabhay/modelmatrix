import json
import httpx
from fastapi.testclient import TestClient

from modelmatrix.serve.api import ServingConfig, create_app

def successful_response() -> httpx.Response:
    """Return a simulated Ollama generation response."""

    return httpx.Response(
        200,
        json={
            "message": {
                "role": "assistant",
                "content": "144",
            },
            "done": True,
            "done_reason": "stop",
            "total_duration": 2_000_000_000,
            "load_duration": 100_000_000,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 500_000_000,
            "eval_count": 2,
            "eval_duration": 1_000_000_000,
        }
    )

def test_generate_returns_response():
    def handler(request: httpx.Request):
        payload = json.loads(request.content)

        assert payload["model"] == "gemma3:4b"
        assert payload["stream"] is False
        assert payload["options"]["num_ctx"] == 2048
        assert payload["think"] is False

        return successful_response()

    app = create_app(
        ServingConfig(think=False),
        transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={"prompt": "What is 12 * 12?"},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["text"] == "144"
    assert data["completion_tokens"] == 2
    assert data["completion_tokens_per_second"] == 2.0
    assert data["request_id"]

def test_generate_rejects_invalid_request():
    def handler(request: httpx.Request):
        raise AssertionError("Backend should not be called.")

    app = create_app(
        ServingConfig(),
        transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={"prompt": ""},
        )

    assert response.status_code == 422

def test_generate_rejects_requests_at_capacity():
    app = create_app(
        ServingConfig(max_inflight=1),
        transport=httpx.MockTransport(lambda request: successful_response()),
    )

    with TestClient(app) as client:
        app.state.admission.acquire()

        try:
            response = client.post(
                "/generate",
                json={"prompt": "Hello"},
            )

            assert response.status_code == 503
        finally:
            app.state.admission.release()

        recovered = client.post(
            "/generate",
            json={"prompt": "Hello"},
        )

        assert recovered.status_code == 200

def test_generate_recovers_after_backend_failure():
    calls = 0

    def handler(request: httpx.Request):
        nonlocal calls
        calls += 1

        if calls == 1:
            return httpx.Response(500)

        return successful_response()

    app = create_app(
        ServingConfig(max_inflight=1),
        transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        first_response = client.post(
            "/generate",
            json={"prompt": "Hello"},
        )
        second_response = client.post(
            "/generate",
            json={"prompt": "Hello"},
        )

    assert first_response.status_code == 502
    assert second_response.status_code == 200

def test_generate_handles_backend_timeout():
    def handler(request: httpx.Request):
        raise httpx.ReadTimeout("Backend timed out.", request=request)

    app = create_app(
        ServingConfig(),
        transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={"prompt": "Hello"},
        )

    assert response.status_code == 504