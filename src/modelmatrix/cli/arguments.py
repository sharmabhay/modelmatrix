from __future__ import annotations # must be at the top of the file for forward references to work
from html import parser
from pathlib import Path
import argparse
import math
import os

# ==========================================
# 1. DEFAULT ARGUMENT VALUES
# ==========================================

DEFAULT_MODEL = "gemma3:4b"
DEFAULT_CONTEXT_LENGTH = 2048
DEFAULT_WARMUP_RUNS = 2
DEFAULT_MEASURED_RUNS = 5
DEFAULT_BENCHMARK_SUITE = "completion"


# ==========================================
# 2. SHARED GENERATION ARGUMENTS
# ==========================================

def add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    """Register generation configuration arguments shared by modelmatrix's execution scripts."""

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Ollama model to execute"
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
        help="Requested model context window"
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable thinking on compatible models"
    )


# ==========================================
# 3. SHARED ARGUMENT VALIDATION
# ==========================================

def validate_generation_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate shared generation arguments."""

    if not args.model.strip():
        parser.error("--model must not be empty")
    if args.context_length <= 0:
        parser.error("--context-length must be positive")


# ==========================================
# 4. INFERENCE ARGUMENT PARSER
# ==========================================

def parse_inference_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments for the inference evaluation runner."""

    parser = argparse.ArgumentParser(description=("Run modelmatrix inference evaluation"))
    add_generation_arguments(parser)

    args = parser.parse_args(argv)
    validate_generation_arguments(parser, args)

    return args


# ==========================================
# 5. BENCHMARK-SPECIFIC ARGUMENTS
# ==========================================

def add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments specific to performance benchmarking."""

    parser.add_argument(
        "--warmups",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help="Number of warm-up requests per workload"
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_MEASURED_RUNS,
        help="Number of measured requests per workload"
    )
    parser.add_argument(
        "--suite",
        choices=("completion", "prompt"),
        default=DEFAULT_BENCHMARK_SUITE,
        help="Select benchmark workload suite"
    )


# ==========================================
# 6. BENCHMARK ARGUMENT VALIDATION
# ==========================================

def validate_benchmark_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate benchmark-specific arguments."""

    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")


# ==========================================
# 7. BENCHMARK ARGUMENT PARSER
# ==========================================

def parse_benchmark_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse both shared generation arguments and benchmark-specific arguments."""

    parser = argparse.ArgumentParser(description=("Run modelmatrix inference benchmarks"))

    # Register both groups of arguments.
    add_generation_arguments(parser)
    add_benchmark_arguments(parser)

    # Parse all arguments together.
    args = parser.parse_args(argv)

    # Validate both groups independently.
    validate_generation_arguments(parser, args)
    validate_benchmark_arguments(parser, args)

    return args


# ==========================================
# 8. COMPARISON ARGUMENT PARSER
# ==========================================

def parse_comparison_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments for comparing previously saved benchmark artifacts."""

    parser = argparse.ArgumentParser(description=("Compare modelmatrix benchmark runs"))
    parser.add_argument(
        "artifacts",
        nargs="+",
        type=Path,
        help="Benchmark JSON artifact paths"
    )
    parser.add_argument(
        "--comparison-type",
        choices=("model", "context"),
        default="model",
        help="Independent experimental variable"
    )
    args = parser.parse_args(argv)

    if len(args.artifacts) < 2:
        parser.error("At least two benchmark artifacts are required")

    return args


# ==========================================
# 9. SERVER ARGUMENTS
# ==========================================

def parse_serving_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate inference server configuration."""

    parser = argparse.ArgumentParser(description="Start the ModelMatrix inference server.")
    parser.add_argument(
        "--model",
        default="gemma3:4b"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=2048
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=4
    )
    parser.add_argument(
        "--backend-timeout",
        type=float,
        default=300.0
    )
    args = parser.parse_args(argv)

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if args.context_length <= 0:
        parser.error("--context-length must be positive.")
    if not 1 <= args.max_inflight <= 16:
        parser.error("--max-inflight must be between 1 and 16.")
    if (not math.isfinite(args.backend_timeout) or args.backend_timeout <= 0):
        parser.error("--backend-timeout must be finite and positive.")

    return args


# ==========================================
# 10. LOAD-TESTING ARGUMENTS
# ==========================================

def parse_loadtest_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate load-testing parameters."""

    parser = argparse.ArgumentParser(description="Benchmark inference server performance.")
    parser.add_argument(
        "--service-url",
        default="http://127.0.0.1:8000"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=20
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=2
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=360.0
    )
    args = parser.parse_args(argv)

    if args.requests <= 0:
        parser.error("--requests must be positive.")
    if not 1 <= args.concurrency <= 16:
        parser.error("--concurrency must be between 1 and 16.")
    if args.concurrency > args.requests:
        parser.error("--concurrency cannot exceed --requests.")
    if args.warmups < 0:
        parser.error("--warmups cannot be negative.")
    if not 1 <= args.max_tokens <= 256:
        parser.error("--max-tokens must be between 1 and 256.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive.")

    return args
