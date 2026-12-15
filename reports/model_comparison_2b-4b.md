# Modelmatrix Benchmark Comparison

Independent variable: model

| Model | Workload | Requested context | Actual context | Thinking | GPU placement | Latency (s) | First chunk (s) | Completion tokens | Completion TPS | Uncached prompt TPS | Cache hit ratio | p95 latency (s) | Length stops | Empty responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3.5:2b-q4_K_M | short | 2048 | 2048 | False | 100.0% | 0.90 | 0.41 | 32.00 | 65.71 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | medium | 2048 | 2048 | False | 100.0% | 1.72 | 0.41 | 86.00 | 65.49 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:2b-q4_K_M | long | 2048 | 2048 | False | 100.0% | 4.41 | 0.41 | 284.00 | 71.07 | N/A | N/A | N/A | 0 | 0 |
| ministral-3:3b | short | 2048 | 2048 | default | 55.3% | 1.72 | 0.37 | 31.00 | 22.98 | N/A | N/A | N/A | 0 | 0 |
| ministral-3:3b | medium | 2048 | 2048 | default | 55.3% | 6.19 | 0.37 | 129.00 | 22.16 | N/A | N/A | N/A | 0 | 0 |
| ministral-3:3b | long | 2048 | 2048 | default | 55.3% | 15.31 | 0.39 | 320.00 | 21.46 | N/A | N/A | N/A | 5 | 0 |
| phi4-mini:3.8b | short | 2048 | 2048 | default | 69.5% | 1.74 | 0.38 | 41.00 | 30.31 | N/A | N/A | N/A | 0 | 0 |
| phi4-mini:3.8b | medium | 2048 | 2048 | default | 69.5% | 3.21 | 0.36 | 85.00 | 29.75 | N/A | N/A | N/A | 0 | 0 |
| phi4-mini:3.8b | long | 2048 | 2048 | default | 69.5% | 10.44 | 0.38 | 304.00 | 30.22 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | short | 2048 | 2048 | default | 46.0% | 3.45 | 0.88 | 34.00 | 13.33 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | medium | 2048 | 2048 | default | 46.0% | 9.89 | 0.88 | 120.00 | 13.38 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | long | 2048 | 2048 | default | 46.0% | 21.02 | 0.82 | 283.00 | 14.02 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | short | 2048 | 2048 | False | 50.2% | 4.67 | 0.58 | 48.00 | 11.75 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | medium | 2048 | 2048 | False | 50.2% | 11.92 | 0.60 | 127.00 | 11.22 | N/A | N/A | N/A | 0 | 0 |
| qwen3.5:4b | long | 2048 | 2048 | False | 50.2% | 29.86 | 0.58 | 320.00 | 10.94 | N/A | N/A | N/A | 5 | 0 |

All performance metrics are medians unless otherwise indicated.

GPU placement is a memory allocation ratio, not compute utilization.

N/A indicates an unavailable measurement.

## Source benchmark runs

- 505090629766: qwen3.5:2b-q4_K_M
- a0b605651c12: ministral-3:3b
- 309f47a24814: phi4-mini:3.8b
- e0f2c350cdf6: gemma3:4b
- 8e396d75760c: qwen3.5:4b
