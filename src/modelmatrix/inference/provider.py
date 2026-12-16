from __future__ import annotations # must be at the top of the file for forward references to work
from dataclasses import dataclass
from time import perf_counter
import json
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
    context_length: int | None = None
    think: bool | None = None # indicates whether the model will perform internal reasoning before generating output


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
    prompt_duration_seconds: float | None
    completion_tokens: int | None
    completion_duration_seconds: float | None

    time_to_first_chunk_seconds: float | None = None
    chunk_interarrival_seconds: tuple[float, ...] = ()
    chunk_count: int = 0
    cached_prompt_tokens: int | None = None
    done_reason: str | None = None

    @property
    def prompt_tokens_per_second(self) -> float | None:
        """Calculate server-reported prompt processing throughput."""

        if (self.prompt_tokens is None or self.prompt_duration_seconds is None or self.prompt_duration_seconds <= 0):
            return None

        return self.prompt_tokens / self.prompt_duration_seconds

    @property
    def completion_tokens_per_second(self) -> float | None:
        """Calculate completion generation throughput."""

        if (self.completion_tokens is None or self.completion_duration_seconds is None or self.completion_duration_seconds <= 0):
            return None

        return self.completion_tokens / self.completion_duration_seconds

    @property
    def uncached_prompt_tokens(self) -> int | None:
        """
        Number of prompt tokens requiring evaluation.
        Returns None if cache information is unavailable or the reported token counts are inconsistent.
        """

        if (self.prompt_tokens is None or self.cached_prompt_tokens is None):
            return None
        if not 0 <= self.cached_prompt_tokens <= self.prompt_tokens:
            return None

        return (self.prompt_tokens - self.cached_prompt_tokens)

    @property
    def prompt_cache_hit_ratio(self) -> float | None:
        """Fraction of prompt tokens retrieved from cache."""

        if (self.uncached_prompt_tokens is None or self.prompt_tokens <= 0):
            return None

        return self.cached_prompt_tokens / self.prompt_tokens

    @property
    def uncached_prompt_tokens_per_second(self) -> float | None:
        """Calculate throughput using only prompt tokens that required computation."""

        token_count = self.uncached_prompt_tokens
        if (token_count is None or self.prompt_duration_seconds is None or self.prompt_duration_seconds <= 0):
            return None

        return token_count / self.prompt_duration_seconds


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

    # Optional response metadata validation.
    @staticmethod
    def _nonnegative_int(value: object) -> int | None:
        if (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
            return value

        return None

    @staticmethod
    def _optional_string(value: object) -> str | None:
        if isinstance(value, str):
            return value

        return None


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

    def _build_payload(self, request: GenerationRequest, stream: bool) -> dict:
        """Translate a modelmatrix generation request into Ollama's native API request format."""

        options = {
            "temperature": request.temperature,
            "num_predict": request.max_tokens
        }

        # Only override the runtime's context length when explicitly requested.
        if request.context_length is not None:
            if request.context_length <= 0:
                raise ValueError("context_length must be positive")

            options["num_ctx"] = request.context_length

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
            "stream": stream,
            "options": options
        }

        # Thinking is a top-level Ollama API parameter, not a member of the options dictionary.
        if request.think is not None:
            payload["think"] = request.think

        return payload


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
        payload = self._build_payload(request, stream=False)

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
            prompt_duration_seconds=self._duration_seconds(data.get("prompt_eval_duration")),
            completion_tokens=completion_tokens,
            completion_duration_seconds=self._duration_seconds(data.get("eval_duration")),
            cached_prompt_tokens=self._nonnegative_int(data.get("prompt_eval_cached_count")),
            done_reason=self._optional_string(data.get("done_reason"))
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


    # ==========================================
    # 7. STREAMING GENERATION
    # ==========================================

    def generate_stream(self, request: GenerationRequest) -> GenerationResult:
        """
        Stream a chat response from Ollama.
        Captures:
        - Complete generated text.
        - Total client-side latency.
        - Time to first non-empty content chunk.
        - Inter-chunk arrival intervals.
        - Server-side inference metrics from the final event.
        Note: A content chunk is not necessarily one model token.
        """

        # Build the streaming request.
        payload = self._build_payload(request, stream=True)

        # Initialize timing and output state.
        start_time = perf_counter()
        first_chunk_time = None
        previous_chunk_time = None
        chunk_interarrival_times = []
        chunks = []
        final_event = None

        # Open the streaming HTTP connection.
        with self._client.stream("POST", "api/chat", json=payload) as response:
            response.raise_for_status()

            # Process newline-delimited JSON events.
            for line in response.iter_lines():
                if not line:
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError("Ollama returned invalid streaming JSON.") from exc

                if not isinstance(event, dict):
                    raise RuntimeError("Ollama streaming event must be a JSON object.")

                # Extract assistant content.
                message = event.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str) and content:
                        current_time = perf_counter()

                        # Record the first non-empty content chunk.
                        if first_chunk_time is None:
                            first_chunk_time = current_time - start_time

                        # Record the interval since the previous chunk.
                        if previous_chunk_time is not None:
                            interval = current_time - previous_chunk_time
                            chunk_interarrival_times.append(interval)
                        previous_chunk_time = current_time

                        chunks.append(content)

                # Capture the final response event.
                if event.get("done") is True:
                    final_event = event

        # Validate stream completion.
        client_latency = perf_counter() - start_time

        if final_event is None:
            raise RuntimeError("Ollama stream ended without a final response event.")

        # Reconstruct the complete response.
        generated_text = "".join(chunks)

        # Extract the final server-side metrics.
        prompt_tokens = final_event.get("prompt_eval_count")
        if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool):
            prompt_tokens = None

        completion_tokens = final_event.get("eval_count")
        if not isinstance(completion_tokens, int) or isinstance(completion_tokens, bool):
            completion_tokens = None

        return GenerationResult(
            text=generated_text,
            client_latency_seconds=client_latency,
            total_duration_seconds=self._duration_seconds(final_event.get("total_duration")),
            load_duration_seconds=self._duration_seconds(final_event.get("load_duration")),
            prompt_tokens=prompt_tokens,
            prompt_duration_seconds=self._duration_seconds(final_event.get("prompt_eval_duration")),
            completion_tokens=completion_tokens,
            completion_duration_seconds=self._duration_seconds(final_event.get("eval_duration")),
            time_to_first_chunk_seconds=first_chunk_time,
            chunk_interarrival_seconds=tuple(chunk_interarrival_times),
            chunk_count=len(chunks),
            cached_prompt_tokens=self._nonnegative_int(final_event.get("prompt_eval_cached_count")),
            done_reason=self._optional_string(final_event.get("done_reason"))
        )
