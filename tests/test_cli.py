import pytest
import importlib
from pathlib import Path

from modelmatrix.cli.arguments import (
    parse_inference_arguments,
    parse_benchmark_arguments,
    parse_comparison_arguments,
)

def test_default_arguments():
    """Verify default configurations for both runners."""

    inference_args = parse_inference_arguments([])

    assert inference_args.model == "gemma3:4b"
    assert inference_args.context_length == 2048
    assert inference_args.think is None

    benchmark_args = parse_benchmark_arguments([])

    assert benchmark_args.model == "gemma3:4b"
    assert benchmark_args.context_length == 2048
    assert benchmark_args.think is None
    assert benchmark_args.warmups == 2
    assert benchmark_args.repetitions == 5
    assert benchmark_args.suite == "completion"

def test_custom_benchmark_arguments():
    """Verify that supplied arguments override defaults."""

    args = parse_benchmark_arguments(
        [
            "--model", "qwen3.5:4b",
            "--context-length", "1024",
            "--no-think",
            "--warmups", "0",
            "--repetitions", "20",
            "--suite", "prompt",
        ]
    )

    assert args.model == "qwen3.5:4b"
    assert args.context_length == 1024
    assert args.think is False
    assert args.warmups == 0
    assert args.repetitions == 20
    assert args.suite == "prompt"

    thinking_args = parse_inference_arguments(["--think"])

    assert thinking_args.think is True

def test_invalid_arguments():
    """Verify that invalid configurations are rejected before inference can execute."""

    invalid_arguments = [
        ["--context-length", "0"],
        ["--warmups", "-1"],
        ["--repetitions", "0"],
        ["--model", ""],
        ["--suite", "invalid"],
    ]

    for arguments in invalid_arguments:
        with pytest.raises(SystemExit) as exc:
            parse_benchmark_arguments(arguments)

        assert exc.value.code == 2

def test_comparison_arguments():
    args = parse_comparison_arguments(
        [
            "baseline.json",
            "candidate.json",
            "--comparison-type", "context",
        ]
    )

    assert args.artifacts == [
        Path("baseline.json"),
        Path("candidate.json"),
    ]
    assert args.comparison_type == "context"

    # At least two artifacts are required.
    with pytest.raises(SystemExit) as exc:
        parse_comparison_arguments(["baseline.json"])

    assert exc.value.code == 2

def test_cli_dispatches_benchmark_arguments(monkeypatch):
    cli = importlib.import_module("modelmatrix.cli.main")
    received = []

    def mock_benchmark(argv):
        received.extend(argv)

    monkeypatch.setattr(
        cli,
        "benchmark_main",
        mock_benchmark,
    )
    cli.main([
        "benchmark",
        "--model",
        "gemma3:4b",
    ])

    assert received == ["--model", "gemma3:4b"]

def test_cli_rejects_unknown_command():
    cli = importlib.import_module("modelmatrix.cli.main")
    with pytest.raises(SystemExit) as exc:
        cli.main(["invalid-command"])

    assert exc.value.code == 2
