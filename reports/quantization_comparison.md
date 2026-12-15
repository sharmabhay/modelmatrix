# Modelmatrix Benchmark Comparison

Independent variable: model

| Model | Workload | Requested context | Actual context | Thinking | GPU placement | Latency (s) | First chunk (s) | Completion tokens | Completion TPS | Uncached prompt TPS | Cache hit ratio | p95 latency (s) | Length stops | Empty responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3.5:2b-q4_K_M | short | 2048 | 2048 | False | 100.0% | 0.90 | 0.41 | 32.00 | 65.71 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | medium | 2048 | 2048 | False | 100.0% | 1.72 | 0.41 | 86.00 | 65.49 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | long | 2048 | 2048 | False | 100.0% | 4.41 | 0.41 | 284.00 | 71.07 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q8_0 | short | 2048 | 2048 | False | 62.9% | 1.39 | 0.45 | 27.00 | 29.15 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q8_0 | medium | 2048 | 2048 | False | 62.9% | 3.88 | 0.45 | 98.00 | 28.55 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q8_0 | long | 2048 | 2048 | False | 62.9% | 11.15 | 0.46 | 301.00 | 28.30 | N/A | N/A | N/A | 0 | 0 |

All performance metrics are medians unless otherwise indicated.

GPU placement is a memory allocation ratio, not compute utilization.

N/A indicates an unavailable measurement.

## Source benchmark runs

- 505090629766: qwen3.5:2b-q4_K_M
- 0d6ac6925d0c: qwen3.5:2b-q8_0
