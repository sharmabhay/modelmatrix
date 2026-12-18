import logging
import uvicorn

from modelmatrix.cli.arguments import parse_serving_arguments
from modelmatrix.serve.api import ServingConfig, create_app

# 1. SERVER ORCHESTRATION
def main(argv: list[str] | None = None) -> None:
    """Configure and launch the inference server."""

    args = parse_serving_arguments(argv)
    logging.basicConfig(level=logging.INFO)

    config = ServingConfig(
        model=args.model,
        base_url=args.ollama_url,
        context_length=args.context_length,
        think=args.think,
        max_inflight=args.max_inflight,
        backend_timeout=args.backend_timeout
    )
    app = create_app(config)

    # Use one server process to maintain a single shared provider and admission-control semaphore.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1
    )


if __name__ == "__main__":
    main()
