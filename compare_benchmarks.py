import json

from modelmatrix.cli import parse_comparison_arguments
from modelmatrix.comparisons import compare_benchmarks 

# ==========================================
# 1. FORMAT OPTIONAL MEASUREMENTS
# ==========================================

def format_value(value: float | int | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.2f}"

def format_percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{(value * 100):.1f}%"


# ==========================================
# 2. LOAD AND COMPARE ARTIFACTS
# ==========================================

def main() -> None:
    args = parse_comparison_arguments()
    artifacts = []
    for path in args.artifacts:
        with path.open("r", encoding="utf-8") as file:
            artifacts.append(json.load(file))

    rows = compare_benchmarks(artifacts, comparison_type=args.comparison_type)


    # ==========================================
    # 3. PRINT MARKDOWN COMPARISON TABLE
    # ==========================================

    print("# Modelmatrix Benchmark Comparison")
    print(f"\nIndependent variable: {args.comparison_type}\n")

    headers = [
        "Model",
        "Workload",
        "Requested context",
        "Actual context",
        "Thinking",
        "GPU placement",
        "Latency (s)",
        "First chunk (s)",
        "Completion tokens",
        "Completion TPS",
        "Uncached prompt TPS",
        "Cache hit ratio",
        "p95 latency (s)",
        "Length stops",
        "Empty responses"
    ]

    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")

    for row in rows:
        values = [
            row["model"],
            row["workload"],
            str(row["requested_context_length"]),
            str(row["actual_context_length"] if row["actual_context_length"] is not None else "N/A"),
            ("default" if row["think"] is None else str(row["think"])),
            format_percentage(row["gpu_memory_fraction"]),
            format_value(row["median_latency_seconds"]),
            format_value(row["median_first_chunk_seconds"]),
            format_value(row["median_completion_tokens"]),
            format_value(row["median_completion_tokens_per_second"]),
            format_value(row["median_uncached_prompt_tokens_per_second"]),
            format_percentage(row["median_cache_hit_ratio"]),
            format_value(row["p95_latency_seconds"]),
            str(row["length_limit_count"]),
            str(row["empty_response_count"])
        ]

        print("| " + " | ".join(values) + " |")


    # ==========================================
    # 4. REPORT MEASUREMENT LIMITATIONS
    # ==========================================

    print("\nAll performance metrics are medians unless otherwise indicated.")
    print("\nGPU placement is a memory allocation ratio, not compute utilization.")
    print("\nN/A indicates an unavailable measurement.")


    # ==========================================
    # 5. REPORT EXPERIMENT PROVENANCE
    # ==========================================

    print("\n## Source benchmark runs\n")

    for artifact in artifacts:
        print(f"- {artifact['run_id']}: {artifact['runtime']['model']}")


if __name__ == "__main__":
    main()
