from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import httpx

# ==========================================
# 1. INFERENCE REQUEST SCHEMA
# ==========================================

@dataclass(frozen=True)
class GenerationRequest:
    """
    Represents one request sent to an inference provider.
    Keeping generation parameters together makes experiments easier to reproduce and compare.
    """

    system_prompt: str
    user_prompt: str
    temperature: float = 0.0
    max_tokens: int = 64


# ==========================================
# 2. INFERENCE RESULT SCHEMA
# ==========================================

@dataclass(frozen=True)
class GenerationResult:
    """
    Represents one completed inference request.
    We capture both client-side and server-side measurements.
    Client latency:
        Time observed by our Python application.
    Server durations:
        Internal measurements reported by Ollama.
    """

    text: str
    client_latency_seconds: float
    total_duration_seconds: float | None
    load_duration_seconds: float | None
    prompt_tokens: int | None
    prompt_eval_duration_seconds: float | None
    completion_tokens: int | None
    eval_duration_seconds: float | None

    @property
    def tokens_per_second(self) -> float | None:
        """Calculate generation throughput using Ollama's completion token count and generation duration."""

        if (self.completion_tokens is None or self.eval_duration_seconds is None or self.eval_duration_seconds <= 0):
            return None

        return (self.completion_tokens / self.eval_duration_seconds)


# ==========================================
# 3. OLLAMA INFERENCE PROVIDER
# ==========================================

class OllamaProvider:
    """
    Communicates with a locally running Ollama server.
    The rest of modelmatrix interacts with this provider through the generate() interface.
    This isolates runtime-specific HTTP behavior from the evaluation and experiment-tracking modules.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "gemma3:4b",
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None
    ) -> None:

        # Validate configuration before creating the client.
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        if not model.strip():
            raise ValueError("model must not be empty.")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")

        # Normalize the URL so endpoint paths are appended correctly.
        normalized_base_url = base_url.rstrip("/") + "/"

        self.model = model

        # Create a reusable HTTP connection pool.
        self._client = httpx.Client(
            base_url=normalized_base_url,
            timeout=timeout,
            transport=transport
        )


    # ==========================================
    # 4. NANOSECONDS TO SECONDS CONVERSION
    # ==========================================

    @staticmethod
    def _duration_seconds(value: object) -> float | None:
        """
        Convert a valid nanosecond measurement into seconds.
        Ollama reports durations in nanoseconds.
        Missing or invalid measurements remain None.
        """

        if not isinstance(value, int) or isinstance(value, bool):
            return None
        if value < 0:
            return None

        return value / 1_000_000_000


    # ==========================================
    # 5. GENERATE A MODEL RESPONSE
    # ==========================================

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """
        Send a non-streaming chat request to Ollama.
        We use non-streaming generation initially because we want one complete response per evaluation example.
        Streaming and TTFT measurement will be introduced in the benchmarking lesson.
        """

        # Construct the native Ollama chat request.
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": request.system_prompt
                },
                {
                    "role": "user",
                    "content": request.user_prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            }
        }

        # Measure the complete request from the client perspective.
        start_time = perf_counter()

        response = self._client.post("api/chat", json=payload)
        response.raise_for_status()

        # Parse the JSON response.
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("Ollama returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise RuntimeError("Ollama response must be a JSON object.")

        # Extract the assistant message.
        message = data.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response contains no valid message.")

        generated_text = message.get("content")
        if not isinstance(generated_text, str):
            raise RuntimeError("Ollama response contains no generated text.")

        # Capture elapsed client-side time.
        client_latency = perf_counter() - start_time

        # Extract token counts from the response if they are valid integers and not booleans.
        raw_prompt_tokens = data.get("prompt_eval_count")
        prompt_tokens = raw_prompt_tokens if isinstance(raw_prompt_tokens, int) and not isinstance(raw_prompt_tokens, bool) else None
        raw_completion_tokens = data.get("eval_count")
        completion_tokens = raw_completion_tokens if isinstance(raw_completion_tokens, int) and not isinstance(raw_completion_tokens, bool) else None

        # Extract server-side token and timing measurements.
        return GenerationResult(
            text=generated_text,
            client_latency_seconds=client_latency,
            total_duration_seconds=self._duration_seconds(data.get("total_duration")),
            load_duration_seconds=self._duration_seconds(data.get("load_duration")),
            prompt_tokens=prompt_tokens,
            prompt_eval_duration_seconds=self._duration_seconds(data.get("prompt_eval_duration")),
            completion_tokens=completion_tokens,
            eval_duration_seconds=self._duration_seconds(data.get("eval_duration"))
        )


    # ==========================================
    # 6. RESOURCE CLEANUP
    # ==========================================

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> OllamaProvider:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
