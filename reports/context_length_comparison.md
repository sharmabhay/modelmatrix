# Modelmatrix Benchmark Comparison

Independent variable: context

| Model | Workload | Requested context | Actual context | Thinking | GPU placement | Latency (s) | First chunk (s) | Completion tokens | Completion TPS | Uncached prompt TPS | Cache hit ratio | p95 latency (s) | Length stops | Empty responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma3:4b | short | 1024 | 2048 | default | 46.0% | 3.13 | 0.81 | 34.00 | 14.49 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | medium | 1024 | 2048 | default | 46.0% | 9.28 | 0.82 | 120.00 | 14.23 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | long | 1024 | 2048 | default | 46.0% | 22.60 | 0.83 | 283.00 | 13.01 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | short | 2048 | 2048 | default | 46.0% | 3.45 | 0.88 | 34.00 | 13.33 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | medium | 2048 | 2048 | default | 46.0% | 9.89 | 0.88 | 120.00 | 13.38 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | long | 2048 | 2048 | default | 46.0% | 21.02 | 0.82 | 283.00 | 14.02 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | short | 4096 | 4096 | default | 46.0% | 3.27 | 0.86 | 34.00 | 14.30 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | medium | 4096 | 4096 | default | 46.0% | 9.23 | 0.85 | 120.00 | 14.24 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | long | 4096 | 4096 | default | 46.0% | 20.73 | 0.88 | 283.00 | 14.28 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | short | 8192 | 8192 | default | 44.1% | 3.24 | 0.79 | 34.00 | 13.90 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | medium | 8192 | 8192 | default | 44.1% | 9.81 | 0.82 | 123.00 | 13.67 | N/A | N/A | N/A | 0 | 0 |
| gemma3:4b | long | 8192 | 8192 | default | 44.1% | 22.05 | 0.81 | 288.00 | 13.60 | N/A | N/A | N/A | 0 | 0 |

All performance metrics are medians unless otherwise indicated.

GPU placement is a memory allocation ratio, not compute utilization.

N/A indicates an unavailable measurement.

## Source benchmark runs

- 00ec7300b40e: gemma3:4b
- e0f2c350cdf6: gemma3:4b
- 1aa13ba8e357: gemma3:4b
- 5260bcc73425: gemma3:4b
