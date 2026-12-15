# Modelmatrix Benchmark Comparison

Independent variable: model

| Model | Workload | Requested context | Actual context | Thinking | GPU placement | Latency (s) | First chunk (s) | Completion tokens | Completion TPS | Uncached prompt TPS | Cache hit ratio | p95 latency (s) | Length stops | Empty responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mistral:7b | short | 2048 | 2048 | default | 48.7% | 3.29 | 0.19 | 31.00 | 9.97 | N/A | N/A | N/A | 0 | 0 |
| mistral:7b | medium | 2048 | 2048 | default | 48.7% | 10.96 | 0.20 | 100.00 | 9.29 | N/A | N/A | N/A | 0 | 0 |
| mistral:7b | long | 2048 | 2048 | default | 48.7% | 35.35 | 0.20 | 320.00 | 9.10 | N/A | N/A | N/A | 5 | 0 |
| qwen2.5:7b | short | 2048 | 2048 | default | 45.0% | 3.37 | 0.36 | 28.00 | 9.28 | N/A | N/A | N/A | 0 | 0 |
| qwen2.5:7b | medium | 2048 | 2048 | default | 45.0% | 9.99 | 0.36 | 82.00 | 8.53 | N/A | N/A | N/A | 0 | 0 |
| qwen2.5:7b | long | 2048 | 2048 | default | 45.0% | 23.28 | 0.37 | 200.00 | 8.73 | N/A | N/A | N/A | 0 | 0 |
| llama3.1:8b | short | 2048 | 2048 | default | 42.0% | 4.70 | 0.43 | 36.00 | 8.42 | N/A | N/A | N/A | 0 | 0 |
| llama3.1:8b | medium | 2048 | 2048 | default | 42.0% | 15.30 | 0.43 | 120.00 | 8.07 | N/A | N/A | N/A | 0 | 0 |
| llama3.1:8b | long | 2048 | 2048 | default | 42.0% | 29.62 | 0.43 | 238.00 | 8.15 | N/A | N/A | N/A | 0 | 0 |

All performance metrics are medians unless otherwise indicated.

GPU placement is a memory allocation ratio, not compute utilization.

N/A indicates an unavailable measurement.

## Source benchmark runs

- 1710f8e1c6e2: mistral:7b
- d857e891ee28: qwen2.5:7b
- d5a196e8af61: llama3.1:8b
