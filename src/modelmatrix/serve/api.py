import logging
import httpx
from contextlib import asynccontextmanager
from dataclasses import dataclass
from threading import BoundedSemaphore
from time import perf_counter
from uuid import uuid4
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from modelmatrix.inference.provider import (
    GenerationRequest,
    OllamaProvider
)

logger = logging.getLogger(__name__)


# ==========================================
# 1. SERVER CONFIGURATION
# ==========================================

# Configuration remains immutable throughout the server's lifetime.

@dataclass(frozen=True)
class ServingConfig:
    """Configuration shared across inference requests."""

    model: str = "gemma3:4b"
    base_url: str = "http://127.0.0.1:11434"
    context_length: int = 2048
    think: bool | None = None
    max_inflight: int = 4
    backend_timeout: float = 300.0


# ==========================================
# 2. HTTP REQUEST AND RESPONSE SCHEMAS
# ==========================================

class GenerateRequest(BaseModel):
    """Validated parameters received from the client."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=4000)
    system_prompt: str = Field(default="", max_length=2000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=64, ge=1, le=256)

class GenerateResponse(BaseModel):
    """Generated output and inference metadata."""

    request_id: str
    model: str
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    completion_tokens_per_second: float | None
    provider_latency_seconds: float
    handler_latency_seconds: float
    done_reason: str | None


# ==========================================
# 3. APPLICATION LIFECYCLE MANAGEMENT
# ==========================================

def create_app(
    config: ServingConfig,
    *,
    transport: httpx.BaseTransport | None = None
) -> FastAPI:
    """Create an inference-serving application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Reuse one provider and HTTP connection pool across requests.
        # The context manager closes the provider when the server stops.
        with OllamaProvider(model=config.model, base_url=config.base_url, timeout=config.backend_timeout,
                            transport=transport) as provider:
            # Limit the number of simultaneous requests admitted to the underlying inference backend.
            app.state.provider = provider
            app.state.admission = BoundedSemaphore(config.max_inflight)

            yield

    app = FastAPI(title="ModelMatrix", version="0.1.0", lifespan=lifespan)


    # ==========================================
    # 4. HEALTH CHECK ENDPOINT
    # ==========================================

    @app.get("/health")
    def health() -> dict:
        """Confirm that the API server is running."""

        return {
            "status": "healthy",
            "model": config.model,
            "max_inflight": config.max_inflight
        }


    # ==========================================
    # 5. INFERENCE ENDPOINT
    # ==========================================

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        """Validate, execute and monitor an inference request."""

        request_id = uuid4().hex
        started = perf_counter()

        # Non-blocking acquisition prevents requests from waiting indefinitely
        # when the server reaches its capacity.
        acquired = app.state.admission.acquire(blocking=False)
        if not acquired:
            logger.warning("request_id=%s status=503 reason=capacity", request_id)
            raise HTTPException(status_code=503, detail="Inference capacity reached.")

        status_code = 500

        try:
            generation_request = GenerationRequest(
                system_prompt=request.system_prompt,
                user_prompt=request.prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                context_length=config.context_length,
                think=config.think
            )
            result = app.state.provider.generate(generation_request)

            response = GenerateResponse(
                request_id=request_id,
                model=config.model,
                text=result.text,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                completion_tokens_per_second=result.completion_tokens_per_second,
                provider_latency_seconds=result.client_latency_seconds,
                handler_latency_seconds=perf_counter() - started,
                done_reason=result.done_reason
            )

            status_code = 200
            return response
        except httpx.TimeoutException as exc:
            status_code = 504
            raise HTTPException(status_code=504, detail="Inference backend timed out.") from exc
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            status_code = 502
            raise HTTPException(status_code=502, detail="Inference backend failed.") from exc
        finally:
            # Always release the slot, including after failures.
            # Otherwise, failed requests could permanently reduce the server's available inference capacity.
            app.state.admission.release()

            logger.info(
                "request_id=%s status=%d latency_seconds=%.4f",
                request_id,
                status_code,
                perf_counter() - started
            )

    return app
