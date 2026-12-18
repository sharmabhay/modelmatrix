import argparse
import sys

from modelmatrix.cli.inference_runner import main as inference_main
from modelmatrix.cli.benchmark_runner import main as benchmark_main
from modelmatrix.cli.comparison_runner import main as comparison_main
from modelmatrix.cli.server_runner import main as server_main
from modelmatrix.serve.loadtest import main as loadtest_main

# ==========================================
# 1. COMMAND DISPATCH
# ==========================================

def main(argv: list[str] | None = None) -> None:
    """Unified command-line interface for ModelMatrix."""

    commands = {
        "evaluate": inference_main,
        "benchmark": benchmark_main,
        "compare": comparison_main,
        "serve": server_main,
        "loadtest": loadtest_main
    }

    parser = argparse.ArgumentParser(
        prog="modelmatrix",
        description="LLM evaluation and inference engineering platform."
    )
    parser.add_argument(
        "command",
        choices=tuple(commands),
        help="Operation to execute."
    )

    arguments = (sys.argv[1:] if argv is None else argv)
    if not arguments:
        parser.print_help()
        return

    # Parse only the selected command.
    # Forward all remaining arguments to the corresponding specialized runner.
    args = parser.parse_args(arguments[:1])
    commands[args.command](arguments[1:])


if __name__ == "__main__":
    main()
