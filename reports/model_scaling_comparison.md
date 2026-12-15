# Modelmatrix Benchmark Comparison

Independent variable: model

| Model | Workload | Requested context | Actual context | Thinking | GPU placement | Latency (s) | First chunk (s) | Completion tokens | Completion TPS | Uncached prompt TPS | Cache hit ratio | p95 latency (s) | Length stops | Empty responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3.5:2b-q4_K_M | short | 2048 | 2048 | False | 100.0% | 0.90 | 0.41 | 32.00 | 65.71 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | medium | 2048 | 2048 | False | 100.0% | 1.72 | 0.41 | 86.00 | 65.49 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | long | 2048 | 2048 | False | 100.0% | 4.41 | 0.41 | 284.00 | 71.07 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | short | 2048 | 2048 | False | 50.2% | 4.67 | 0.58 | 48.00 | 11.75 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | medium | 2048 | 2048 | False | 50.2% | 11.92 | 0.60 | 127.00 | 11.22 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | long | 2048 | 2048 | False | 50.2% | 29.86 | 0.58 | 320.00 | 10.94 | N/A | N/A | N/A | 5 | 0 |

All performance metrics are medians unless otherwise indicated.

GPU placement is a memory allocation ratio, not compute utilization.

N/A indicates an unavailable measurement.

## Source benchmark runs

- 505090629766: qwen3.5:2b-q4_K_M
- 8e396d75760c: qwen3.5:4b
